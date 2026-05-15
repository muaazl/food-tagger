import numpy as np
from config import AUTO_THRESHOLD, REVIEW_THRESHOLD, GK_MIN_SCORE, GK_MAX_TAGS
from rules import detect_region, detect_bt, get_guaranteed_gk_from_bt, boost_gk_from_name

def get_status(confidence, has_tags, source=""):
    if not has_tags:
        return "LOW"
    if source in ("keyword", "category", "default"):
        return "AUTO"
    if confidence >= AUTO_THRESHOLD:
        return "AUTO"
    if confidence >= REVIEW_THRESHOLD:
        return "REVIEW"
    return "LOW"


def _normalise(text: str) -> str:
    return text.lower().replace('-', ' ').replace('&', ' ').replace("'", '')


def _get_pool(bt: str, bt_gk_index: dict, dict_embeddings: np.ndarray,
              dict_keywords: list[str]) -> tuple[np.ndarray, list[str]]:
    """
    Return the constrained embedding matrix and keyword list for this BT.
    Falls back to the full GK dict if BT has no mapping entry.
    """
    bt_lower = bt.strip().lower()
    # Case-insensitive lookup
    matched_bt = next((k for k in bt_gk_index if k.strip().lower() == bt_lower), None)

    if matched_bt and bt_gk_index[matched_bt]:
        indices     = bt_gk_index[matched_bt]
        pool_emb    = dict_embeddings[indices]
        pool_kw     = [dict_keywords[i] for i in indices]
        return pool_emb, pool_kw

    # Fallback: full GK dict (BT not yet in the mapping)
    return dict_embeddings, dict_keywords


def _build_bt_gk_index(bt_gk_map: dict, gk_keywords: list[str]) -> dict[str, list[int]]:
    """
    Pre-compute {bt: [indices into full GK keyword list]}.
    Keywords in the map but not in the GK dict are warned and skipped.
    Call this once after loading dictionaries.
    """
    kw_to_idx = {kw.strip().lower(): i for i, kw in enumerate(gk_keywords)}
    index     = {}
    missing_total = 0

    for bt, keywords in bt_gk_map.items():
        indices, missing = [], []
        for kw in keywords:
            idx = kw_to_idx.get(kw.strip().lower())
            if idx is not None:
                indices.append(idx)
            else:
                missing.append(kw)
        index[bt] = indices
        if missing:
            missing_total += len(missing)
            print(f"  ⚠ BT '{bt}': keywords not in GK dict → {missing}")

    if missing_total:
        print(f"  Total missing from GK dict: {missing_total} "
              f"(add them to dict_gk.csv or fix spelling)")
    return index


def _intersect_gk(sku_name: str, pool_keywords: list[str], bt: str) -> list[str]:
    """
    Find pool keywords where every significant word appears in the SKU name.
    Subset deduplication: if keyword A's words are a strict subset of
    keyword B's words AND A doesn't contain the BT word, drop A.
    (Stops "Chicken" surviving alongside "Chicken Pizza" for a pizza SKU.)
    """
    STOP = {'a', 'an', 'the', 'and', 'with', 'for', 'of'}
    name_words = set(_normalise(sku_name).split())
    bt_words   = set(_normalise(bt).split()) if bt else set()

    matched, matched_sets = [], []
    for kw in pool_keywords:
        kw_words = {w for w in _normalise(kw).split() if w not in STOP}
        if len(kw_words) >= 2 and kw_words.issubset(name_words):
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


def _semantic_multi(query_vec, pool_emb: np.ndarray, pool_kw: list[str]) -> tuple[list[str], float]:
    """
    Semantic search within the constrained BT pool.
    Near-duplicate filter (0.90) and redundancy filter (0.85) still apply.
    """
    scores = query_vec @ pool_emb.T

    qualifying = np.where(scores >= GK_MIN_SCORE)[0]

    if len(qualifying) == 0:
        # Pool too restrictive — return top 3 as low-confidence hints
        top = np.argsort(scores)[::-1][:3]
        return [pool_kw[i] for i in top], float(np.mean(scores[top]))

    # Near-duplicate filter: skip tags that are essentially the SKU name itself
    filtered = np.array([i for i in qualifying if scores[i] < 0.90])
    if len(filtered) == 0:
        filtered = qualifying

    sorted_idx = filtered[np.argsort(scores[filtered])[::-1]]

    # Redundancy filter: don't pick two tags that are semantically near-identical
    selected, selected_vecs = [], []
    for idx in sorted_idx:
        if len(selected) >= GK_MAX_TAGS:
            break
        vec = pool_emb[idx]
        if selected_vecs and np.max(np.array(selected_vecs) @ vec) >= 0.85:
            continue
        selected.append(idx)
        selected_vecs.append(vec)

    if not selected:
        selected = list(sorted_idx[:GK_MAX_TAGS])

    return [pool_kw[i] for i in selected], float(np.mean(scores[selected]))


def match_bt(sku_name, description, query_vec, dict_embeddings, dict_keywords):
    bt_rule, source = detect_bt(sku_name, description)
    if bt_rule:
        return bt_rule, 1.0, source
    bt_tag, score = _semantic_single(query_vec, dict_embeddings, dict_keywords)
    return bt_tag, score, "semantic"


def match_region(sku_name, description, category, query_vec, dict_embeddings, dict_keywords):
    region, source = detect_region(sku_name, description, category)
    return region, 1.0, source

def _specificity_filter(sku_name: str, tags: list[str], bt: str) -> list[str]:
    """
    Reject any tag where a specific word (not a BT word, not a stop word)
    does not appear in the SKU name.
    Stops "Orange Juice" leaking into "Avocado Juice" results etc.
    """
    STOP     = {'a', 'an', 'the', 'and', 'with', 'for', 'of', '&', '-'}
    name_words = set(_normalise(sku_name).split())
    bt_words   = set(_normalise(bt).split()) if bt else set()
    skip       = STOP | bt_words

    kept = []
    for tag in tags:
        specific = set(_normalise(tag).split()) - skip
        if any(w not in name_words for w in specific):
            continue
        kept.append(tag)
    return kept


def match_gk(sku_name, description, category, query_vec, dict_embeddings, dict_keywords,
             bt: str, bt_gk_index: dict) -> tuple[list[str], float]:
    """
    GK matching fully constrained to the BT's keyword pool.

    Layers (in priority order):
      1. Keyword intersection  — multi-word matches from SKU name within pool
      2. Name-level boosts     — Seafood, Avurudu, Set Menu
      3. Semantic              — best matches within pool

    Because the pool only contains keywords valid for this BT,
    cross-type noise (Lime Mojito for Juice, Devilled Chicken for Pizza)
    is structurally impossible.
    """
    pool_emb, pool_kw = _get_pool(bt, bt_gk_index, dict_embeddings, dict_keywords)

    guaranteed        = get_guaranteed_gk_from_bt(bt)
    intersected       = _intersect_gk(sku_name, pool_kw, bt)
    boosted           = boost_gk_from_name(sku_name, description, category)
    semantic_raw, conf = _semantic_multi(query_vec, pool_emb, pool_kw)
    semantic = _specificity_filter(sku_name, semantic_raw, bt)

    seen, merged = set(), []
    for tag in guaranteed + intersected + boosted + semantic:
        key = tag.lower().strip()
        if key not in seen:
            seen.add(key)
            merged.append(tag)

    return merged[:GK_MAX_TAGS + 4], conf


def tag_all_skus(sku_names, sku_categories, query_embeddings,
                 dict_embeddings, dict_keywords, bt_gk_index: dict,
                 sku_descriptions=None):
    results = []
    if sku_descriptions is None:
        sku_descriptions = [""] * len(sku_names)

    for i, qvec in enumerate(query_embeddings):
        name     = sku_names[i]
        desc     = sku_descriptions[i]
        category = sku_categories[i]

        bt_tag, bt_conf, bt_source = match_bt(
            name, desc, qvec, dict_embeddings["bt"], dict_keywords["bt"])

        gk_tags, gk_conf = match_gk(
            name, desc, category, qvec,
            dict_embeddings["gk"], dict_keywords["gk"],
            bt=bt_tag, bt_gk_index=bt_gk_index)

        region_tag, region_conf, region_source = match_region(
            name, desc, category, qvec,
            dict_embeddings["region"], dict_keywords["region"])

        results.append({
            "suggested_gk":      ", ".join(gk_tags),
            "gk_confidence":     round(gk_conf, 3),
            "gk_status":         get_status(gk_conf, bool(gk_tags)),
            "suggested_bt":      bt_tag,
            "bt_confidence":     round(bt_conf, 3),
            "bt_status":         get_status(bt_conf, bool(bt_tag), bt_source),
            "bt_source":         bt_source,
            "suggested_region":  region_tag,
            "region_confidence": round(region_conf, 3),
            "region_status":     get_status(region_conf, bool(region_tag), region_source),
            "region_source":     region_source,
        })
    return results