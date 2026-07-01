# ─────────────────────────────────────────────────────────────
#  embedder.py  —  Embedding model + dictionary caching
# ─────────────────────────────────────────────────────────────

import os
import xxhash
import json
import joblib
import numpy as np
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder
from config import MODEL_NAME, CACHE_DIR, HASH_STORAGE_PATH, RERANKER_MODEL_NAME

def _content_fingerprint(content: str) -> str:
    """Returns a fingerprint (hash) of the content."""
    return xxhash.xxh64(content.encode()).hexdigest()

def compute_hashes(file_paths: list[str]) -> dict:
    """
    Compute xxhash for a list of file paths.
    """
    hashes = {}
    for path in file_paths:
        if os.path.exists(path):
            with open(path, "rb") as f:
                hashes[path] = xxhash.xxh64(f.read()).hexdigest()
        else:
            hashes[path] = None
    return hashes

def load_hashes() -> dict:
    if os.path.exists(HASH_STORAGE_PATH):
        with open(HASH_STORAGE_PATH, "r") as f:
            return json.load(f)
    return {}

def save_hashes(hashes: dict):
    os.makedirs(os.path.dirname(HASH_STORAGE_PATH), exist_ok=True)
    with open(HASH_STORAGE_PATH, "w") as f:
        json.dump(hashes, f, indent=4)


# Singletons
_model_instance = None
_reranker_instance = None

def load_model() -> BGEM3FlagModel:
    """Download (first time) and load the BGE-M3 model."""
    global _model_instance
    if _model_instance is None:
        print(f"  Loading BGE-M3 model: {MODEL_NAME}")
        _model_instance = BGEM3FlagModel(MODEL_NAME, use_fp16=False) # CPU fallback
    return _model_instance

def load_reranker() -> CrossEncoder:
    """Load the cross-encoder reranker via sentence-transformers CrossEncoder.

    FlagReranker.compute_score() internally calls tokenizer.prepare_for_model()
    which was removed from slow tokenizers in transformers 5.x. CrossEncoder
    from sentence-transformers handles tokenization correctly and exposes
    .predict(pairs) which returns an equivalent list of float scores.
    """
    global _reranker_instance
    if _reranker_instance is None:
        print(f"  Loading Reranker: {RERANKER_MODEL_NAME}")
        _reranker_instance = CrossEncoder(RERANKER_MODEL_NAME)
    return _reranker_instance


def embed_texts(model: BGEM3FlagModel, texts: list[str], batch_size: int = 64) -> dict:
    """
    Generate Dense and Sparse embeddings using BGE-M3.
    """
    if not texts:
        return {"dense": [], "sparse": []}
    
    print(f"  Encoding {len(texts)} items...")
    # BGE-M3 returns a dict: {'dense_vecs': ndarray, 'lexical_weights': list[dict]}
    out = model.encode(texts, return_dense=True, return_sparse=True, return_colbert_vecs=False, batch_size=batch_size)
    
    return {
        "dense": out['dense_vecs'],
        "sparse": out['lexical_weights']
    }

def embed_dictionary_incremental(
    model: BGEM3FlagModel,
    domain: str,
    dict_key: str,
    keywords: list[str]
) -> dict:
    """
    Incremental embedding: only encodes keywords that are missing from the persistent disk cache.
    Saves massive amount of time on server restarts (drops 6 mins to <1 sec).
    """
    # Use distinct cache files per domain and dictionary type
    cache_path = os.path.join(CACHE_DIR, f"{domain}_{dict_key}_incremental.pkl")
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    if os.path.exists(cache_path):
        try:
            item_cache = joblib.load(cache_path)
        except Exception:
            item_cache = {}
    else:
        item_cache = {}
        
    missing_keywords = [kw for kw in keywords if kw not in item_cache]
            
    if missing_keywords:
        print(f"  [Incremental Cache] Encoding {len(missing_keywords)} new items for {domain}/{dict_key}...")
        # Batch encode the missing keywords
        new_embs = embed_texts(model, missing_keywords)
        
        for i, kw in enumerate(missing_keywords):
            item_cache[kw] = {
                "dense": new_embs["dense"][i],
                "sparse": new_embs["sparse"][i]
            }
        
        # Save updated cache back to disk
        joblib.dump(item_cache, cache_path)
    else:
        print(f"  [Incremental Cache] All {len(keywords)} items for {domain}/{dict_key} found in cache.")
        
    # Reconstruct the aligned full output in the exact order of `keywords`
    dense_list = []
    sparse_list = []
    for kw in keywords:
        dense_list.append(item_cache[kw]["dense"])
        sparse_list.append(item_cache[kw]["sparse"])
        
    return {
        "dense": np.array(dense_list),
        "sparse": sparse_list
    }

def embed_queries(model: BGEM3FlagModel, queries: list[str], domain: str, cache_key: str = "sku_queries") -> dict:
    """
    Batch-encode SKU query strings.
    """
    return embed_texts(model, queries)
