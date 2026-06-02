## 2025-06-02 - [SKU Query Embedding Caching]
**Learning:** Large SKU datasets (100k+ rows) often contain significant redundancy (~36% in the food dataset) and are re-processed across training and inference runs. Persistent global caching of SKU query embeddings significantly reduces repeated encoding time.
**Action:** Centralized `embed_queries` in `src/embedder.py` with a persistent `joblib` disk cache. Used this centralized function in both the main inference pipeline and the `ZeroShotClassifier` training flow.
