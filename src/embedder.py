# ─────────────────────────────────────────────────────────────
#  embedder.py  —  Embedding model + dictionary caching
#
#  Embeddings for the dictionaries are cached to disk so they
#  aren't recomputed on every run. The cache auto-invalidates
#  when the source CSV file is modified (checked via mtime).
# ─────────────────────────────────────────────────────────────

import os
import hashlib
import joblib
import numpy as np
from sentence_transformers import SentenceTransformer
from config import MODEL_NAME, CACHE_DIR, DICT_PATHS


def _cache_path(dict_key: str) -> str:
    return os.path.join(CACHE_DIR, f"embeddings_{dict_key}.pkl")


def _content_fingerprint(keywords: list[str]) -> str:
    """
    Returns a fingerprint (hash) of the keyword list content.
    """
    content = "|".join(keywords)
    return hashlib.md5(content.encode()).hexdigest()


def load_model() -> SentenceTransformer:
    """Download (first time) and load the embedding model."""
    print(f"  Loading model: {MODEL_NAME}")
    print("  (First run downloads ~120MB. Cached locally after that.)")
    model = SentenceTransformer(MODEL_NAME)
    return model


def embed_dictionary(
    model: SentenceTransformer,
    dict_key: str,
    keywords: list[str],
    force_refresh: bool = False,
) -> np.ndarray:
    """
    Embed a list of keywords and cache the result to disk.

    Cache is invalidated automatically when the source CSV changes.
    Pass force_refresh=True to re-embed even if cache is valid
    (use this after adding new keywords to a dictionary).

    Returns a 2D numpy array of shape (n_keywords, embedding_dim).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = _cache_path(dict_key)

    current_fingerprint = _content_fingerprint(keywords)

    # Try to load from cache
    if not force_refresh and os.path.exists(cache_file):
        try:
            cached = joblib.load(cache_file)
            if cached.get("fingerprint") == current_fingerprint:
                print(f"  [{dict_key.upper()}] Loaded from cache ({len(keywords)} keywords)")
                return cached["embeddings"]
        except Exception:
            pass
            
    print(f"  [{dict_key.upper()}] Cache miss or outdated — re-embedding...")

    # Re-embed
    print(f"  [{dict_key.upper()}] Embedding {len(keywords)} keywords...")
    embeddings = model.encode(
        keywords,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # normalised → dot product == cosine similarity
    )

    joblib.dump({"fingerprint": current_fingerprint, "embeddings": embeddings}, cache_file)
    print(f"  [{dict_key.upper()}] Cached to {cache_file}")

    return embeddings


def embed_queries(model: SentenceTransformer, queries: list[str]) -> np.ndarray:
    """
    Batch-encode all SKU query strings at once.
    Much faster than encoding one-by-one.
    Returns a 2D numpy array of shape (n_skus, embedding_dim).
    """
    return model.encode(
        queries,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,   # must match how dict embeddings were encoded
    )
