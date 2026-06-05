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
from config import MODEL_NAME, CACHE_DIR


def _cache_path(domain: str, dict_key: str) -> str:
    """Returns the path to the domain-specific dictionary cache file."""
    return os.path.join(CACHE_DIR, f"{domain}_dict_{dict_key}.pkl")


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
    domain: str,
    dict_key: str,
    keywords: list[str],
    force_refresh: bool = False,
) -> np.ndarray:
    """
    Embed a list of keywords and cache the result to disk.
    Caches are domain-isolated (e.g. food_dict_gk.pkl).

    Cache is invalidated automatically when:
      - the source CSV changes (keyword content differs), OR
      - a different encoder model is used (model name included in fingerprint)
    Pass force_refresh=True to re-embed unconditionally.

    Returns a 2D numpy array of shape (n_keywords, embedding_dim).
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = _cache_path(domain, dict_key)

    # Include model name in fingerprint so switching encoders (e.g. bge-m3 -> SetFit)
    # automatically invalidates the dict cache.
    model_name = getattr(model, '_model_card_vars', {}).get('model_name', '') or \
                 str(getattr(model, 'model_card_data', {}))
    # Fallback: use the model's config path as identity
    try:
        model_id = str(model[0].auto_model.config._name_or_path)
    except Exception:
        model_id = repr(type(model))
    current_fingerprint = _content_fingerprint(keywords) + "|" + hashlib.md5(model_id.encode()).hexdigest()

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


def embed_queries(model: SentenceTransformer, queries: list[str], domain: str, cache_key: str = "sku_queries") -> np.ndarray:
    """
    Batch-encode SKU query strings with persistent disk caching.
    Caches are domain-isolated (e.g. food_sku_queries.pkl).
    Only encodes unique queries that aren't already in the cache.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = os.path.join(CACHE_DIR, f"{domain}_{cache_key}.pkl")

    # Load existing cache
    cache = {}
    if os.path.exists(cache_file):
        try:
            cache = joblib.load(cache_file)
        except Exception:
            pass

    # Identify unique queries and which ones need encoding
    unique_queries = list(set(queries))
    needed = [q for q in unique_queries if q not in cache]

    if needed:
        print(f"  [{cache_key.upper()}] Encoding {len(needed)} new unique queries...")
        new_embs = model.encode(
            needed,
            batch_size=64,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        for q, emb in zip(needed, new_embs):
            cache[q] = emb

        # Save updated cache
        joblib.dump(cache, cache_file)
        print(f"  [{cache_key.upper()}] Updated cache with {len(needed)} new embeddings.")

    # Build final array in the original order
    # Optimization: using a list comprehension + np.array is efficient for this scale
    return np.array([cache[q] for q in queries])
