# ─────────────────────────────────────────────────────────────
#  matcher.py  —  Tag matching pipeline
# ─────────────────────────────────────────────────────────────

import numpy as np
from config import AUTO_THRESHOLD, REVIEW_THRESHOLD, GK_MIN_SCORE, GK_MAX_TAGS

# Shared stop words for keyword matching and filtering
STOP_WORDS = {'a', 'an', 'the', 'and', 'with', 'for', 'of'}
_NORM_TRANS = str.maketrans("-&", "  ", "'")

# Broad category words that can bypass the specificity filter (e.g. Seafood, Fast Food)
UMBRELLA_WORDS = {
    "beverage", "beverages", "dessert", "desserts", "seafood",
    "fast", "food", "foods", "bakery", "short", "eat", "eats",
    "sweet", "sweets", "salad", "salads", "side", "dish", "dishes",
    "appetizer", "appetizers", "starter", "starters", "snack", "snacks",
    "condiment", "condiments", "indian", "chinese", "sri", "lankan",
    "thai", "mexican", "western", "italian", "japanese", "korean",
    "cuisine", "cafe", "coffee", "tea", "portion", "portions"
}


def get_status(confidence, has_tags, source=""):
    if not has_tags:
        return "LOW"
    if source in ("override", "trained", "zero-shot", "category", "default"):
        # trained / zero-shot confidence is a probability (0–1); use thresholds
        if source == "override":
            return "AUTO"
        if confidence >= AUTO_THRESHOLD:
            return "AUTO"
        if confidence >= REVIEW_THRESHOLD:
            return "REVIEW"
        return "LOW"
    if source == "keyword":
        return "AUTO"
    if confidence >= AUTO_THRESHOLD:
        return "AUTO"
    if confidence >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "LOW"


def _normalise(text: str) -> str:
    return text.lower().translate(_NORM_TRANS)


def _get_pool(bt: str, bt_gk_index: dict, dict_embeddings: np.ndarray,
              dict_keywords: list[str], dict_word_sets: list[set]) -> tuple[np.ndarray, list[str], list[set]]:
    """
    Return the constrained embedding matrix, keyword list, and word sets for this BT.
    Falls back to the full GK dict if BT has no mapping entry.
    """
    bt_lower = bt.strip().lower()
    # Optimization: O(1) lookup instead of linear search
    indices = bt_gk_index.get(bt_lower)

    if indices:
        pool_emb = dict_embeddings[indices]
        pool_kw  = [dict_keywords[i] for i in indices]
        pool_ws  = [dict_word_sets[i] for i in indices]
        return pool_emb, pool_kw, pool_ws

    return dict_embeddings, dict_keywords, dict_word_sets


def _build_bt_gk_index(bt_gk_map: dict, gk_keywords: list[str]) -> dict[str, list[int]]:
    """
    Pre-compute {bt_lower: [indices into full GK keyword list]}.
    Keywords in the map but not in the GK dict are warned and skipped.
    Call this once after loading dictionaries.
    """
    kw_to_idx     = {kw.strip().lower(): i for i, kw in enumerate(gk_keywords)}
    index         = {}
    missing_total = 0
    missing_samples = []

    for bt, keywords in bt_gk_map.items():
        indices, missing = [], []
        for kw in keywords:
            idx = kw_to_idx.get(kw.strip().lower())
            if idx is not None:
                indices.append(idx)
            else:
                missing.append(kw)
        # Optimization: Normalize key for O(1) lookup later
        index[bt.strip().lower()] = indices
        if missing:
            missing_total += len(missing)
            if len(missing_samples) < 5:
                missing_samples.append(f"BT '{bt}': {missing}")

    if missing_total:
        print(f"  ⚠ {missing_total} keywords in BT->GK map not found in GK dictionary.")
        print(f"    Examples:")
        for sample in missing_samples:
            print(f"      - {sample}")
        print(f"    (Add them to dict_gk.csv or fix spelling)")
    return index


def _intersect_gk(sku_name_words: set, pool_keywords: list[str], pool_word_sets: list[set], bt_words: set) -> list[str]:
    """
    Find pool keywords where every significant word appears in the SKU name.
    Subset deduplication: if keyword A's words are a strict subset of
    keyword B's words AND A doesn't contain the BT word, drop A.
    """
    matched, matched_sets = [], []
    for kw, kw_words in zip(pool_keywords, pool_word_sets):
        # Optimization: use pre-calculated word sets and set intersection
        if len(kw_words) >= 2 and kw_words.issubset(sku_name_words):
            matched.append(kw)
            matched_sets.append(kw_words)

    # Subset dedup
    final = []
    for i, (kw, ws) in enumerate(zip(matched, matched_sets)):
        redundant = any(
            ws < other_ws and not ws.intersection(bt_words)
            for j, other_ws in enumerate(matched_sets) if i != j
        )
        if not redundant:
            final.append(kw)
    return final


def _semantic_single(query_vec, dict_embeddings, dict_keywords):
    scores   = query_vec @ dict_embeddings.T
    best_idx = int(np.argmax(scores))
    score    = float(scores[best_idx])
    tag      = dict_keywords[best_idx] if score >= REVIEW_THRESHOLD else ""
    return tag, score


def _semantic_multi(query_vec, pool_emb: np.ndarray, pool_kw: list[str], pool_ws: list[set]) -> tuple[list[str], list[set], float]:
    """
    Semantic search within the constrained BT pool.
    Near-duplicate filter (0.90) and redundancy filter (0.85) still apply.
    """
    scores     = query_vec @ pool_emb.T
    qualifying = np.where(scores >= GK_MIN_SCORE)[0]

    if len(qualifying) == 0:
        # Optimization: argpartition is faster than full sort if we only need top 3
        if len(scores) > 3:
            top = np.argpartition(scores, -3)[-3:]
            top = top[np.argsort(scores[top])[::-1]]
        else:
            top = np.argsort(scores)[::-1]
        return [pool_kw[i] for i in top], [pool_ws[i] for i in top], float(np.mean(scores[top]))

    # Near-duplicate filter (0.90)
    filtered = np.array([i for i in qualifying if scores[i] < 0.90])
    if len(filtered) == 0:
        filtered = qualifying

    # Optimization: sort only the qualifying indices
    sorted_idx = filtered[np.argsort(scores[filtered])[::-1]]

    selected, selected_indices = [], []
    selected_vecs = []
    for idx in sorted_idx:
        if len(selected) >= GK_MAX_TAGS:
            break
        vec = pool_emb[idx]
        # Optimization: use simple loop for redundancy check to avoid np.array overhead
        # for very small number of tags (GK_MAX_TAGS is typically 4)
        is_redundant = False
        for svec in selected_vecs:
            if svec @ vec >= 0.85:
                is_redundant = True
                break
        if is_redundant:
            continue

        selected.append(pool_kw[idx])
        selected_indices.append(idx)
        selected_vecs.append(vec)

    if not selected:
        for idx in sorted_idx[:GK_MAX_TAGS]:
            selected.append(pool_kw[idx])
            selected_indices.append(idx)

    return selected, [pool_ws[i] for i in selected_indices], float(np.mean(scores[selected_indices]))


def _specificity_filter(sku_name_words: set, tags: list[str], tag_word_sets: list[set], bt_words: set, umbrella_words: set = None) -> list[str]:
    """
    Reject any tag where a specific word (not a BT word, not a stop word, not an umbrella word)
    does not appear in the SKU name.
    Stops "Orange Juice" leaking into "Avocado Juice" results etc.
    """
    if umbrella_words is None:
        umbrella_words = set()
    skip = STOP_WORDS | bt_words | umbrella_words

    kept = []
    for tag, ws in zip(tags, tag_word_sets):
        # Optimization: use pre-calculated word sets
        specific = ws - skip
        if any(w not in sku_name_words for w in specific):
            continue
        kept.append(tag)
    return kept





# ─────────────────────────────────────────────────────────────
#  BT matching
# ─────────────────────────────────────────────────────────────

def match_bt(vec, classifier) -> tuple[str, float, str]:
    """
    Uses the ZeroShotClassifier to predict BT using precomputed vector.
    Falls back to empty string if confidence is below REVIEW_THRESHOLD.
    """
    bt_tag, confidence, source = classifier.predict_bt(vec)

    if confidence < REVIEW_THRESHOLD:
        return "", confidence, source

    return bt_tag, confidence, source


# ─────────────────────────────────────────────────────────────
#  Third Tag matching
# ─────────────────────────────────────────────────────────────

def match_third_tag(vec, sku_name, description, classifier) -> tuple[str, float, str]:
    """Uses the ZeroShotClassifier (with overrides) to predict Third Tag."""
    tag, conf, source = classifier.predict_third_tag(vec, sku_name, description)
    if source != "override" and conf < REVIEW_THRESHOLD:
        return "", conf, source
    return tag, conf, source


# ─────────────────────────────────────────────────────────────
#  GK matching
# ─────────────────────────────────────────────────────────────

def match_gk(sku_name, description, category, query_vec, dict_embeddings, dict_keywords,
             bt: str, bt_words: set, bt_gk_index: dict, classifier,
             gk_word_sets: list[set], sku_name_words: set, umbrella_words: set = None) -> tuple[list[str], float]:
    """
    GK matching — three layers merged in priority order:
      1. Umbrella/category tags from BT  (Beverage, Desserts, Short Eats…)
      2. Trained classifier predictions (if model was trained on GK)
      3. Keyword intersection from SKU name within BT pool
      4. Semantic similarity within BT pool, filtered for specificity
    """
    pool_emb, pool_kw, pool_ws = _get_pool(bt, bt_gk_index, dict_embeddings, dict_keywords, gk_word_sets)

    guaranteed   = classifier.get_guaranteed_gk(bt)
    
    # Run the trained classifier if available
    trained_gk, trained_conf, source = classifier.predict_gk(query_vec)
    trained_gk_ws = [
        {w for w in _normalise(tag).split() if w not in STOP_WORDS}
        for tag in trained_gk
    ]
    trained_gk_filtered = _specificity_filter(sku_name_words, trained_gk, trained_gk_ws, bt_words, umbrella_words)
    
    intersected  = _intersect_gk(sku_name_words, pool_kw, pool_ws, bt_words)
    semantic_raw, semantic_ws, conf = _semantic_multi(query_vec, pool_emb, pool_kw, pool_ws)
    semantic     = _specificity_filter(sku_name_words, semantic_raw, semantic_ws, bt_words, umbrella_words)

    # Overall confidence logic: if trained, use that. Otherwise use semantic conf.
    final_conf = trained_conf if source == "trained" else conf

    seen, merged = set(), []
    for tag in guaranteed + trained_gk_filtered + intersected + semantic:
        key = tag.lower().strip()
        if key not in seen:
            seen.add(key)
            merged.append(tag)

    # If the BT has a constrained GK pool, restrict all tags (including trained ones)
    # to this pool to block standalone/out-of-context GK tags from leaking.
    bt_lower = bt.strip().lower()
    if bt_lower in bt_gk_index:
        pool_kw_set = {k.strip().lower() for k in pool_kw}
        merged = [tag for tag in merged if tag.strip().lower() in pool_kw_set]

    return merged[:GK_MAX_TAGS + 4], final_conf


# ─────────────────────────────────────────────────────────────
#  Full tagging loop
# ─────────────────────────────────────────────────────────────

def tag_all_skus(sku_names, sku_categories, query_embeddings,
                 dict_embeddings, dict_keywords, bt_gk_index: dict,
                 classifier, sku_descriptions=None, umbrella_words: set = None):
    from config import get_third_tag_name
    results = []
    if sku_descriptions is None:
        sku_descriptions = [""] * len(sku_names)

    if umbrella_words is None:
        from loader import mine_umbrella_words_from_training
        umbrella_words = mine_umbrella_words_from_training(classifier.domain)

    # Pre-calculate GK word sets for faster intersection matching
    gk_keywords = dict_keywords.get("gk", [])
    gk_word_sets = [
        {w for w in _normalise(kw).split() if w not in STOP_WORDS}
        for kw in gk_keywords
    ]

    # Pre-calculate BT word sets for lookup
    bt_keywords = dict_keywords.get("bt", [])
    bt_word_sets_mapped = {
        bt.strip().lower(): set(_normalise(bt).split()) for bt in bt_keywords
    }
    bt_word_sets_mapped[""] = set()

    for i, qvec in enumerate(query_embeddings):
        name     = sku_names[i]
        desc     = sku_descriptions[i]
        category = sku_categories[i]

        sku_name_words = set(_normalise(name).split())

        bt_tag, bt_conf, bt_source = match_bt(qvec, classifier)
        bt_tag_lower = bt_tag.strip().lower()
        bt_words = bt_word_sets_mapped.get(bt_tag_lower, set())

        gk_tags, gk_conf = match_gk(
            name, desc, category, qvec,
            dict_embeddings["gk"], dict_keywords["gk"],
            bt=bt_tag_lower, bt_words=bt_words, bt_gk_index=bt_gk_index,
            classifier=classifier,
            gk_word_sets=gk_word_sets,
            sku_name_words=sku_name_words
        )

        third_tag_name, third_tag_conf, third_tag_source = match_third_tag(
            qvec, name, desc, classifier
        )

        domain = classifier.domain
        tag_key    = "suggested_region" if domain == "food" else "suggested_category"
        conf_key   = "region_confidence" if domain == "food" else "category_confidence"
        status_key = "region_status" if domain == "food" else "category_status"
        source_key = "region_source" if domain == "food" else "category_source"

        res = {
            "suggested_gk":      ", ".join(gk_tags),
            "gk_confidence":     round(gk_conf, 3),
            "gk_status":         get_status(gk_conf, bool(gk_tags)),
            "suggested_bt":      bt_tag,
            "bt_confidence":     round(bt_conf, 3),
            "bt_status":         get_status(bt_conf, bool(bt_tag), bt_source),
            "bt_source":         bt_source,
            tag_key:             third_tag_name,
            conf_key:            round(third_tag_conf, 3),
            status_key:          get_status(third_tag_conf, bool(third_tag_name), third_tag_source),
            source_key:          third_tag_source,
        }
        results.append(res)
    return results