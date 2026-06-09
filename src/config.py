# ─────────────────────────────────────────────────────────────
#  config.py  —  All settings for the PickMe SKU Tagger
#  Fill in the paths below before running.
# ─────────────────────────────────────────────────────────────

import os

# ── Paths ──────────────────────────────────────────────────
def get_data_dir(domain: str) -> str:
    return os.path.join("data", domain)

def get_dict_paths(domain: str) -> dict[str, str]:
    base = get_data_dir(domain)
    paths = {
        "gk": os.path.join(base, "dict_gk.csv"),
        "bt": os.path.join(base, "dict_bt.csv"),
    }
    if domain == "food":
        paths["region"] = os.path.join(base, "dict_region.csv")
    elif domain == "market":
        paths["category"] = os.path.join(base, "dict_category.csv")
    return paths

def get_sku_input_path(domain: str) -> str:
    return os.path.join(get_data_dir(domain), "skus.csv")

def get_output_path(domain: str) -> str:
    return os.path.join("output", f"{domain}_tagged_skus.csv")

def get_training_data_path(domain: str) -> str:
    return os.path.join(get_data_dir(domain), "training_data.csv")

def get_bt_gk_map_path(domain: str) -> str:
    return os.path.join(get_data_dir(domain), "bt_gk_map.csv")


# ── Qdrant & Embedding Storage ──────────────────────────────
QDRANT_STORAGE_PATH = "data/qdrant"
HASH_STORAGE_PATH = os.path.join("cache", "model_hashes.json")

# ── Hybrid Retrieval Settings ────────────────────────────────
USE_HYBRID_SEARCH = True
USE_RERANKER = True
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"

TOP_K_DENSE = 50
TOP_K_SPARSE = 50
TOP_K_FUSED = 10

# Options: "rrf" or "weighted"
FUSION_METHOD = "rrf"
ALPHA = 0.5  # Weight for Dense in weighted fusion: (ALPHA * dense) + ((1-ALPHA) * sparse)
RERANKER_THRESHOLD = 0.85

# ── Embedding model ──────────────────────────────────────────
# all-mpnet-base-v2: significantly better English accuracy than
# the multilingual MiniLM. Most SKUs are in English so the
# multilingual model was unnecessary. Switch back to
# paraphrase-multilingual-MiniLM-L12-v2 if Sinhala SKUs become frequent.
MODEL_NAME = "BAAI/bge-m3"

# ── Embedding cache ──────────────────────────────────────────
# Auto-invalidates when the dict CSV file changes.
CACHE_DIR = "cache"

# ── Confidence thresholds ────────────────────────────────────
AUTO_THRESHOLD   = 0.72
REVIEW_THRESHOLD = 0.50

# ── Generic Keywords specific settings ──────────────────────
# BT→GK boost now handles all umbrella tags (Bakery, Short Eats,
# Beverage, Desserts etc.) reliably. The semantic pass only needs
# to find the 2-3 product-specific name tags per SKU.
# Raising GK_MIN_SCORE hard cuts false matches like
# "Ambarella Juice → Falooda" (similar in embedding space
# because both are exotic Sri Lankan drinks, but wrong).
GK_MIN_SCORE = 0.64   # raised — only genuinely close matches pass
GK_MAX_TAGS  = 4      # position analysis shows correct tags are in
                      # top 4; noise clusters in positions 5-8

# ── Portal CSV column names ──────────────────────────────────
# Adjust if portal exports with different casing
COL_NAME        = "Name"
COL_DESCRIPTION = "Description"
COL_INPUT_CATEGORY = "Category"      # seller category (unreliable but still useful signal)
COL_GK          = "Generic keywords"
COL_BT          = "basictype"

def get_third_tag_col(domain: str) -> str:
    return "region" if domain == "food" else "category"

def get_third_tag_name(domain: str) -> str:
    return "Region" if domain == "food" else "Category"

GK_NEAR_DUPLICATE_THRESHOLD = 0.85  # was 0.90 — bge-m3 scores slightly lower
GK_REDUNDANCY_THRESHOLD     = 0.85  # was 0.82 — tighter to cut same-BT variants