# ─────────────────────────────────────────────────────────────
#  classifier.py  —  Zero-shot + Trained BT/Region Classifier
#
#  Replaces rules.py entirely.
#
#  How it works:
#    1. Each BT/Region class has a rich semantic description.
#    2. bge-m3 embeds those descriptions once at startup (cached).
#    3. For each SKU, cosine similarity picks the best class.
#    4. If data/training_data.csv exists, a LogisticRegression is
#       trained on top of bge-m3 embeddings — much more accurate.
#
#  To add a new BT:  add one entry to BT_DESCRIPTIONS below.
#  To add a new Region: add one entry to REGION_DESCRIPTIONS.
#  No code changes needed anywhere else.
# ─────────────────────────────────────────────────────────────

import os
import hashlib
import numpy as np
import joblib





# ─────────────────────────────────────────────────────────────
#  ZeroShotClassifier
# ─────────────────────────────────────────────────────────────

class ZeroShotClassifier:
    """
    Classifies SKU Basic Type and a third tag (Region/Category) using bge-m3 embeddings.

    Modes (auto-selected at startup):
      • trained  — LogisticRegression on bge-m3 embeddings, trained from
                   data/training_data.csv.  Most accurate.
      • zero-shot— Cosine similarity to BT/Third Tag description embeddings.
                   Works with zero labeled data.

    Third Tag overrides always run first to handle
    dataset-specific quirks that the model cannot know from food names alone.
    """

    def __init__(self, model, domain: str, descriptions: dict, cache_dir: str = "cache", training_data_path: str = None, force_retrain: bool = False):
        self.model     = model
        self.domain    = domain
        self.cache_dir = cache_dir
        self._trained  = False
        self.TRAINING_DATA = training_data_path
        # _active_model: may be replaced by SetFit fine-tuned encoder for market domain.
        # Always use this for SKU query embedding so training and inference are consistent.
        self._active_model = model

        self.bt_descs = descriptions.get("bt_descriptions", {})
        self.third_tag_descs = descriptions.get("third_tag_descriptions", {})
        self.third_tag_overrides = descriptions.get("third_tag_overrides", {})
        self.bt_to_gk_umbrella = descriptions.get("bt_to_gk_umbrella", {})

        # Embed BT descriptions
        self.bt_labels = list(self.bt_descs.keys())
        self.bt_embs   = self._embed_cached(
            list(self.bt_descs.values()), f"{domain}_classifier_bt_descs"
        )

        # Embed Third Tag descriptions
        self.third_tag_labels = list(self.third_tag_descs.keys())
        self.third_tag_embs   = self._embed_cached(
            list(self.third_tag_descs.values()), f"{domain}_classifier_third_tag_descs"
        )

        # Attempt to train sklearn classifiers if labeled data exists
        self._try_train(force_retrain=force_retrain)

    # ── Internal helpers ──────────────────────────────────────

    def _embed_cached(self, texts: list[str], cache_key: str) -> np.ndarray:
        """Embed a list of texts with disk caching."""
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        fingerprint = hashlib.md5("|".join(texts).encode()).hexdigest()

        if os.path.exists(cache_file):
            try:
                cached = joblib.load(cache_file)
                if cached.get("fingerprint") == fingerprint:
                    return cached["embeddings"]
            except Exception:
                pass

        out = self.model.encode(
            texts,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        embs = out['dense_vecs']
        joblib.dump({"fingerprint": fingerprint, "embeddings": embs}, cache_file)
        return embs

    def _try_train(self, force_retrain: bool = False):
        """
        If data/training_data.csv exists, train LogisticRegression classifiers
        for BT and Region on top of bge-m3 embeddings.

        Required CSV columns:  Name, basictype, region
        Optional CSV columns:  Description, Category
        """
        if not os.path.exists(self.TRAINING_DATA):
            print("  [Classifier] No training_data.csv found — using zero-shot mode")
            return

        try:
            import pandas as pd
            from sklearn.linear_model import LogisticRegression
            from sklearn.preprocessing import LabelEncoder, MultiLabelBinarizer
            from sklearn.multiclass import OneVsRestClassifier

            cache_file = os.path.join(self.cache_dir, f"{self.domain}_classifier_model.pkl")

            # Always load from cache if it exists to avoid retraining unless explicitly wiped (e.g. via --clean)
            if os.path.exists(cache_file):
                try:
                    cached = joblib.load(cache_file)
                    self._bt_enc = cached["bt_enc"]
                    self._bt_clf = cached["bt_clf"]
                    self._third_tag_enc = cached["third_tag_enc"]
                    self._third_tag_clf = cached["third_tag_clf"]
                    self._gk_enc = cached.get("gk_enc")
                    self._gk_clf = cached.get("gk_clf")
                    self._trained = True
                    print(f"  [Classifier] ✓ Loaded trained model from cache ({self.domain})")
                    return
                except Exception:
                    pass
                    
            import xxhash

            df = pd.read_csv(self.TRAINING_DATA, dtype=str).fillna("")

            # Hash Validation
            from embedder import compute_hashes, load_hashes, save_hashes
            from config import get_dict_paths
            
            paths_to_hash = [self.TRAINING_DATA] + list(get_dict_paths(self.domain).values())
            current_hashes = compute_hashes(paths_to_hash)
            stored_hashes = load_hashes()
            
            # Create a combined hash for this domain to check if anything changed
            domain_hash_key = f"{self.domain}_training_state"
            import json
            current_domain_state = xxhash.xxh64(json.dumps(current_hashes, sort_keys=True).encode()).hexdigest()
            
            if not force_retrain and stored_hashes.get(domain_hash_key) == current_domain_state:
                if os.path.exists(cache_file):
                    try:
                        cached = joblib.load(cache_file)
                        self._bt_enc = cached["bt_enc"]
                        self._bt_clf = cached["bt_clf"]
                        self._third_tag_enc = cached["third_tag_enc"]
                        self._third_tag_clf = cached["third_tag_clf"]
                        self._gk_enc = cached.get("gk_enc")
                        self._gk_clf = cached.get("gk_clf")
                        self._trained = True
                        print(f"  [Classifier] ✓ Loaded trained model from cache ({self.domain}) (Hashes match)")
                        return
                    except Exception:
                        pass
            
            print(f"  [Classifier] Training required (force_retrain={force_retrain} or hash changed).")

            # Drop rows with no BT or Third Tag label
            from config import get_third_tag_col, COL_GK, COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY
            from loader import build_sku_query
            
            target_col = get_third_tag_col(self.domain)
            missing = {"Name", "basictype", target_col, COL_GK} - set(df.columns)
            if missing:
                print(f"  ⚠ training_data.csv missing columns: {missing} — using zero-shot")
                return

            df = df[df["basictype"].str.strip() != ""]
            df = df[df[target_col].str.strip() != ""]
            df = df[df[COL_GK].str.strip() != ""]

            if len(df) < 10:
                print(f"  ⚠ Only {len(df)} labeled rows — need ≥10. Using zero-shot.")
                return

            # Build query strings exactly matching inference
            queries = []
            for _, row in df.iterrows():
                query = build_sku_query(row, COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY)
                queries.append(query)

            print(f"  [Classifier] Training on {len(df)} labeled SKUs...")
            
            active_model = self.model
            
            # Optimization: Use centralized cached embedding function
            from embedder import embed_queries
            
            embed_cache_key = "training_queries"
            embs = embed_queries(active_model, queries, domain=self.domain, cache_key=embed_cache_key)
            X = embs["dense"]

            # ── BT classifier ──────────────────────────────────
            # NOTE: class_weight="balanced" is intentionally NOT used here.
            # With ~1530 BT classes and only ~6 samples/class, lbfgs silently
            # converges to all-zero weights under balanced weighting, causing
            # every SKU to predict class index 0 (the first alphabetically).
            bt_raw = df["basictype"].str.strip().tolist()
            self._bt_enc = LabelEncoder().fit(bt_raw)
            y_bt = self._bt_enc.transform(bt_raw)
            self._bt_clf = LogisticRegression(
                max_iter=1000, C=5.0
            ).fit(X, y_bt)

            # ── Third Tag classifier ──────────────────────────────
            third_tag_raw = df[target_col].str.strip().tolist()
            self._third_tag_enc = LabelEncoder().fit(third_tag_raw)
            y_third_tag = self._third_tag_enc.transform(third_tag_raw)
            self._third_tag_clf = LogisticRegression(
                max_iter=1000, C=5.0, class_weight="balanced"
            ).fit(X, y_third_tag)

            # ── GK classifier (Multi-label) ───────────────────────
            gk_raw = [[tag.strip() for tag in tags.split(",") if tag.strip()] for tags in df[COL_GK]]
            self._gk_enc = MultiLabelBinarizer()
            y_gk = self._gk_enc.fit_transform(gk_raw)
            base_clf = LogisticRegression(max_iter=1000, C=5.0, class_weight="balanced")
            self._gk_clf = OneVsRestClassifier(base_clf).fit(X, y_gk)

            n_bt     = len(set(bt_raw))
            n_third_tag = len(set(third_tag_raw))
            n_gk_tags = len(self._gk_enc.classes_)
            self._trained = True
            print(
                f"  [Classifier] ✓ Trained — "
                f"{len(df)} examples | {n_bt} BTs | {n_third_tag} {target_col.capitalize()}s | {n_gk_tags} GK tags"
            )

            # Save to cache
            os.makedirs(self.cache_dir, exist_ok=True)
            joblib.dump({
                "bt_enc": self._bt_enc,
                "bt_clf": self._bt_clf,
                "third_tag_enc": self._third_tag_enc,
                "third_tag_clf": self._third_tag_clf,
                "gk_enc": self._gk_enc,
                "gk_clf": self._gk_clf
            }, cache_file)
            
            stored_hashes[domain_hash_key] = current_domain_state
            save_hashes(stored_hashes)

        except Exception as e:
            print(f"  ⚠ Classifier training failed: {e} — using zero-shot")

    # ── Public API ────────────────────────────────────────────

    def predict_bt(self, vec: np.ndarray) -> tuple[str, float, str]:
        """
        Returns (bt_label, confidence, source).
        source is one of: 'trained', 'zero-shot'
        """
        vec_2d = vec.reshape(1, -1) if vec.ndim == 1 else vec

        if self._trained:
            proba = self._bt_clf.predict_proba(vec_2d)[0]
            best  = int(np.argmax(proba))
            conf  = float(proba[best])
            if conf >= 0.4:
                return self._bt_enc.classes_[best], conf, "trained"

        # Zero-shot: cosine similarity to BT description embeddings
        if not self.bt_labels:
            return "", 0.0, "zero-shot"
            
        scores = (vec_2d @ self.bt_embs.T)[0]
        best   = int(np.argmax(scores))
        return self.bt_labels[best], float(scores[best]), "zero-shot"

    def predict_gk(self, vec: np.ndarray) -> tuple[list[str], float, str]:
        """
        Returns (list_of_gk_tags, confidence, source).
        Confidence is the average probability of the predicted tags.
        Returns empty list if not trained or if no tags meet the threshold.
        """
        if not self._trained or getattr(self, "_gk_clf", None) is None:
            return [], 0.0, "zero-shot"
            
        vec_2d = vec.reshape(1, -1) if vec.ndim == 1 else vec
        proba = self._gk_clf.predict_proba(vec_2d)[0]
        threshold = 0.5
        predicted_indices = np.where(proba >= threshold)[0]
        
        if len(predicted_indices) == 0:
            return [], 0.0, "zero-shot"
            
        tags = self._gk_enc.classes_[predicted_indices].tolist()
        conf = float(np.mean(proba[predicted_indices]))
        return tags, conf, "trained"

    def predict_third_tag(
        self, vec: np.ndarray, name: str, description: str = ""
    ) -> tuple[str, float, str]:
        """
        Returns (third_tag_label, confidence, source).
        source is one of: 'override', 'trained', 'zero-shot'
        Checks third_tag_overrides first — these are dataset-specific rules
        that the model cannot infer from food names alone.
        """
        text = (name + " " + description).lower().strip()

        # Override check (O(n), n ≈ 20 — negligible cost)
        for trigger, third_tag in self.third_tag_overrides.items():
            if trigger in text:
                return third_tag, 1.0, "override"

        vec_2d = vec.reshape(1, -1) if vec.ndim == 1 else vec

        if self._trained:
            proba = self._third_tag_clf.predict_proba(vec_2d)[0]
            best  = int(np.argmax(proba))
            conf  = float(proba[best])
            if conf >= 0.4:
                return self._third_tag_enc.classes_[best], conf, "trained"

        # Zero-shot
        if not self.third_tag_labels:
            return "", 0.0, "zero-shot"
            
        scores = (vec_2d @ self.third_tag_embs.T)[0]
        best   = int(np.argmax(scores))
        return self.third_tag_labels[best], float(scores[best]), "zero-shot"

    def get_guaranteed_gk(self, bt: str) -> list[str]:
        """
        Return umbrella GK tags for a BT.
        e.g. bt='Iced Coffee' → ['Iced Coffee', 'Beverage', 'Coffee']
        These are tags the semantic GK search cannot reliably find on its own.
        """
        return self.bt_to_gk_umbrella.get(bt, [])
