# ─────────────────────────────────────────────────────────────
#  embedder.py  —  Embedding model + dictionary caching
# ─────────────────────────────────────────────────────────────

import os
import xxhash
import json
import joblib
import numpy as np
from FlagEmbedding import BGEM3FlagModel, FlagReranker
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

def load_reranker() -> FlagReranker:
    """Load the cross-encoder reranker."""
    global _reranker_instance
    if _reranker_instance is None:
        print(f"  Loading Reranker: {RERANKER_MODEL_NAME}")
        _reranker_instance = FlagReranker(RERANKER_MODEL_NAME, use_fp16=False)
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

def embed_dictionary(
    model: BGEM3FlagModel,
    domain: str,
    dict_key: str,
    keywords: list[str]
) -> dict:
    """
    Helper to embed dictionaries, returning dense and sparse.
    (Caching is now handled by Qdrant incremental updates, but we can return raw vectors here).
    """
    return embed_texts(model, keywords)

def embed_queries(model: BGEM3FlagModel, queries: list[str], domain: str, cache_key: str = "sku_queries") -> dict:
    """
    Batch-encode SKU query strings.
    """
    return embed_texts(model, queries)
