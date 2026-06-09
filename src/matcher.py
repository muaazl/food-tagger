# ─────────────────────────────────────────────────────────────
#  matcher.py  —  Tag matching pipeline
# ─────────────────────────────────────────────────────────────

import numpy as np
from config import AUTO_THRESHOLD, REVIEW_THRESHOLD, GK_MIN_SCORE, GK_MAX_TAGS, TOP_K_FUSED, FUSION_METHOD, ALPHA, RERANKER_THRESHOLD, USE_RERANKER

# Shared stop words for keyword matching and filtering
STOP_WORDS = {'a', 'an', 'the', 'and', 'with', 'for', 'of'}
_NORM_TRANS = str.maketrans("-&", "  ", "'")

def _normalise(text: str) -> str:
    return text.lower().translate(_NORM_TRANS)

def get_status(confidence, has_tags, source=""):
    if not has_tags:
        return "LOW"
    if source in ("override", "trained", "zero-shot", "category", "default"):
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


def _rrf_fusion(dense_results, sparse_results, k=60) -> list:
    """Reciprocal Rank Fusion"""
    scores = {}
    
    for rank, hit in enumerate(dense_results):
        tag = hit.payload.get("tag")
        if tag not in scores:
            scores[tag] = 0
        scores[tag] += 1 / (k + rank + 1)
        
    for rank, hit in enumerate(sparse_results):
        tag = hit.payload.get("tag")
        if tag not in scores:
            scores[tag] = 0
        scores[tag] += 1 / (k + rank + 1)
        
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"tag": tag, "score": score, "source": "rrf"} for tag, score in fused]


def _weighted_fusion(dense_results, sparse_results, alpha=ALPHA) -> list:
    """Weighted Sum Fusion"""
    scores = {}
    
    for hit in dense_results:
        tag = hit.payload.get("tag")
        scores[tag] = scores.get(tag, 0) + alpha * hit.score
        
    for hit in sparse_results:
        tag = hit.payload.get("tag")
        scores[tag] = scores.get(tag, 0) + (1 - alpha) * hit.score
        
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"tag": tag, "score": score, "source": "weighted"} for tag, score in fused]


def match_bt(vec_dense, classifier) -> tuple[str, float, str]:
    bt_tag, confidence, source = classifier.predict_bt(vec_dense)
    if confidence < REVIEW_THRESHOLD:
        return "", confidence, source
    return bt_tag, confidence, source


def match_third_tag(vec_dense, sku_name, description, classifier) -> tuple[str, float, str]:
    tag, conf, source = classifier.predict_third_tag(vec_dense, sku_name, description)
    if source != "override" and conf < REVIEW_THRESHOLD:
        return "", conf, source
    return tag, conf, source


def match_gk_hybrid(sku_name, description, query_dense, query_sparse, qdrant_manager, reranker, classifier, bt: str) -> tuple[list[str], float]:
    # 1. Guaranteed tags from classifier
    guaranteed = classifier.get_guaranteed_gk(bt)
    
    # 2. Trained GK tags
    trained_gk, trained_conf, source = classifier.predict_gk(query_dense)
    
    # 3. Hybrid Search
    dense_hits, sparse_hits = qdrant_manager.search_hybrid(
        dense_query=query_dense, 
        sparse_query=query_sparse, 
        limit=50, 
        filter_dict_type="gk"
    )
    
    if FUSION_METHOD == "rrf":
        fused_candidates = _rrf_fusion(dense_hits, sparse_hits)
    else:
        fused_candidates = _weighted_fusion(dense_hits, sparse_hits)
        
    top_candidates = fused_candidates[:TOP_K_FUSED]
    
    # 4. Reranking Layer (Conditional)
    # We use reranking if trained_conf is low, or to validate the top hybrid candidates
    reranked_tags = []
    final_conf = 0.0
    
    # Early Exit: If Qdrant's dense search is already very confident, skip the slow reranker.
    skip_reranker = False
    if dense_hits and dense_hits[0].score >= 0.85:
        skip_reranker = True
    
    if top_candidates and USE_RERANKER and reranker is not None and not skip_reranker:
        query_text = (sku_name + " " + description).strip()
        pairs = [[query_text, c["tag"]] for c in top_candidates]
        
        # sentence-transformers CrossEncoder predict
        raw_scores = reranker.predict(pairs)
        
        # Ensure scores is a list of native Python floats to avoid JSON serialization errors
        if isinstance(raw_scores, float) or hasattr(raw_scores, 'item') and raw_scores.ndim == 0:
            scores = [float(raw_scores)]
        else:
            scores = [float(s) for s in raw_scores]
            
        scored_candidates = []
        for c, score in zip(top_candidates, scores):
            # Soft specificity validation: allow match if reranker > 0.85
            if score >= RERANKER_THRESHOLD:
                scored_candidates.append((c["tag"], score))
                
        scored_candidates.sort(key=lambda x: x[1], reverse=True)
        
        reranked_tags = [tag for tag, score in scored_candidates[:GK_MAX_TAGS]]
        if scored_candidates:
            final_conf = scored_candidates[0][1] # Highest reranker score as confidence
    else:
        # Fallback if no reranker
        reranked_tags = [c["tag"] for c in top_candidates[:GK_MAX_TAGS]]
        if top_candidates:
            final_conf = min(1.0, top_candidates[0]["score"]) # Approximation
            
    # Combine results
    seen = set()
    merged = []
    for tag in guaranteed + trained_gk + reranked_tags:
        key = tag.lower().strip()
        if key not in seen:
            seen.add(key)
            merged.append(tag)
            
    # Priority confidence: if trained is strong, use it. Else use reranker confidence.
    conf = trained_conf if (source == "trained" and trained_conf >= 0.8) else final_conf
    
    return merged[:GK_MAX_TAGS + 4], conf


def tag_all_skus(sku_names, sku_categories, query_embeddings, qdrant_manager, reranker, classifier, sku_descriptions=None):
    results = []
    if sku_descriptions is None:
        sku_descriptions = [""] * len(sku_names)
        
    # query_embeddings is now a list of dicts: [{"dense": [...], "sparse": {...}}, ...]
    
    for i, qvec in enumerate(query_embeddings):
        name = sku_names[i]
        desc = sku_descriptions[i]
        category = sku_categories[i]
        
        dense_vec = qvec["dense"]
        sparse_vec = qvec["sparse"]
        
        bt_tag, bt_conf, bt_source = match_bt(dense_vec, classifier)
        
        gk_tags, gk_conf = match_gk_hybrid(
            name, desc, dense_vec, sparse_vec,
            qdrant_manager, reranker, classifier, bt_tag
        )
        
        third_tag_name, third_tag_conf, third_tag_source = match_third_tag(
            dense_vec, name, desc, classifier
        )
        
        domain = classifier.domain
        tag_key = "suggested_region" if domain == "food" else "suggested_category"
        conf_key = "region_confidence" if domain == "food" else "category_confidence"
        status_key = "region_status" if domain == "food" else "category_status"
        source_key = "region_source" if domain == "food" else "category_source"
        
        res = {
            "suggested_gk": ", ".join(gk_tags),
            "gk_confidence": round(gk_conf, 3),
            "gk_status": get_status(gk_conf, bool(gk_tags)),
            "suggested_bt": bt_tag,
            "bt_confidence": round(bt_conf, 3),
            "bt_status": get_status(bt_conf, bool(bt_tag), bt_source),
            "bt_source": bt_source,
            tag_key: third_tag_name,
            conf_key: round(third_tag_conf, 3),
            status_key: get_status(third_tag_conf, bool(third_tag_name), third_tag_source),
            source_key: third_tag_source,
        }
        results.append(res)
        
    return results