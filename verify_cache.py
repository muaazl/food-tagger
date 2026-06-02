import os
import shutil
import numpy as np
from sentence_transformers import SentenceTransformer
from src.embedder import embed_queries

def test_embed_queries_caching():
    model = SentenceTransformer("BAAI/bge-m3")
    queries = ["Apple Juice", "Orange Juice", "Apple Juice"] # One duplicate

    # Clean cache first
    if os.path.exists("cache/embeddings_test_cache.pkl"):
        os.remove("cache/embeddings_test_cache.pkl")

    print("First run (should encode)...")
    embs1 = embed_queries(model, queries, cache_key="test_cache")

    print("Second run (should load from cache)...")
    embs2 = embed_queries(model, queries, cache_key="test_cache")

    # Verify results are identical
    assert np.allclose(embs1, embs2)
    assert embs1.shape == (3, 1024) # bge-m3 dim is 1024

    print("Verification successful!")

if __name__ == "__main__":
    test_embed_queries_caching()
