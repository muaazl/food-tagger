# ─────────────────────────────────────────────────────────────
#  config.py  —  All settings for the PickMe SKU Tagger
#  Fill in the paths below before running.
# ─────────────────────────────────────────────────────────────

# ── Dictionary CSV paths (exported from Google Sheet tabs) ──
# Each file: one keyword per row, no header row
DICT_PATHS = {
    "gk":     "data/dict_gk.csv",      # Generic Keywords  (~2000 entries)
    "bt":     "data/dict_bt.csv",      # Basic Type        (~900 entries)
    "region": "data/dict_region.csv",  # Region            (~20 entries)
}

# ── Input / Output ───────────────────────────────────────────
SKU_INPUT_PATH = "data/skus.csv"       # CSV exported from portal
OUTPUT_PATH    = "output/tagged_skus.csv"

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
COL_CATEGORY    = "Category"      # seller category (unreliable but still useful signal)
COL_GK          = "Generic keywords"
COL_BT          = "basictype"
COL_REGION      = "region"

GK_NEAR_DUPLICATE_THRESHOLD = 0.85  # was 0.90 — bge-m3 scores slightly lower
GK_REDUNDANCY_THRESHOLD     = 0.85  # was 0.82 — tighter to cut same-BT variants