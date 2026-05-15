# PickMe Food — SKU Tagger

Automated SKU tagging using semantic similarity.
Tags each SKU with Generic Keywords, Basic Type, and Region
from your allowed dictionary — no API cost, runs fully locally.

---

## Setup (first time only)

### 1. Install Python dependencies
```bash
pip install -r requirements.txt
```

### 2. Export your dictionaries from Google Sheets
- Open your Google Sheet with the 3 dictionary tabs
- For each tab: File → Download → CSV
- Rename and place them:
  - `data/dict_gk.csv`     ← Generic Keywords tab
  - `data/dict_bt.csv`     ← Basic Type tab
  - `data/dict_region.csv` ← Region tab
- Each CSV should have one keyword per row, no header row

### 3. Export your SKU list from the portal
- Export as CSV from the portal
- Place it at: `data/skus.csv`

---

## Running

```bash
# From the project root folder:
python src/main.py
```

Output is saved to `output/tagged_skus.csv`

### Flags

```bash
# Force re-embed dictionaries (run this after adding new keywords to a dict CSV)
python src/main.py --refresh

# Use a different input file
python src/main.py --input path/to/other_skus.csv

# Use a different output path
python src/main.py --output path/to/results.csv
```

---

## Output columns

The output CSV keeps all original portal columns and adds:

| Column             | Description                                      |
|--------------------|--------------------------------------------------|
| suggested_gk       | Comma-separated GK tags from dictionary          |
| gk_confidence      | Avg similarity score (0–1) for GK tags           |
| gk_status          | AUTO / REVIEW / LOW                              |
| suggested_bt       | Single BT tag from dictionary                    |
| bt_confidence      | Similarity score (0–1)                           |
| bt_status          | AUTO / REVIEW / LOW                              |
| suggested_region   | Single Region tag from dictionary                |
| region_confidence  | Similarity score (0–1)                           |
| region_status      | AUTO / REVIEW / LOW                              |

### Status meanings

- **AUTO**   → High confidence (≥ 0.72). Can go straight to portal without QC.
- **REVIEW** → Medium confidence (0.50–0.72). Human should verify.
- **LOW**    → Low confidence (< 0.50). Suggestions shown but human must decide.

---

## Review workflow

1. Open `output/tagged_skus.csv` in Google Sheets
2. Filter `gk_status` / `bt_status` / `region_status` by AUTO first
3. Copy the `suggested_*` columns into `Generic keywords`, `basictype`, `region`
4. For REVIEW rows: check suggestions and approve or fix
5. For LOW rows: tag manually (top suggestions still visible as starting point)
6. Upload final CSV to portal

---

## After adding new keywords to the dictionary

1. Export the updated tab from Google Sheets → overwrite the dict CSV
2. Run with `--refresh` so embeddings are recalculated:
   ```bash
   python src/main.py --refresh
   ```

---

## File structure

```
pickme_sku_tagger/
├── requirements.txt
├── README.md
├── data/
│   ├── dict_gk.csv          ← Export from GK tab
│   ├── dict_bt.csv          ← Export from BT tab
│   ├── dict_region.csv      ← Export from Region tab
│   └── skus.csv             ← Export from portal
├── cache/                   ← Auto-created. Stores embeddings between runs.
├── output/                  ← Auto-created. Tagged results go here.
└── src/
    ├── config.py            ← All settings and thresholds
    ├── loader.py            ← Dictionary + SKU loading
    ├── embedder.py          ← Embedding model + caching
    ├── matcher.py           ← Similarity matching logic
    └── main.py              ← Entry point
```

---

## Tuning thresholds

Edit `src/config.py`:

```python
AUTO_THRESHOLD   = 0.72   # raise if too many wrong AUTO tags
REVIEW_THRESHOLD = 0.50   # lower if too many items landing in LOW
GK_MIN_SCORE     = 0.52   # raise to cut noisy GK suggestions
GK_MAX_TAGS      = 8      # lower if GK results are too broad
```

Run against your 50–100 quality-tagged validation SKUs,
compare suggested tags to known-correct tags, then adjust.
