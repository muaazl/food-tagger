# ─────────────────────────────────────────────────────────────
#  loader.py  —  Load keyword dictionaries from CSV files
# ─────────────────────────────────────────────────────────────

import os
import pandas as pd
from config import DICT_PATHS


def load_dictionaries() -> dict[str, list[str]]:
    """
    Load all three keyword dictionaries from their CSV files.
    Each CSV has one keyword per row with no header.
    Returns a dict: { "gk": [...], "bt": [...], "region": [...] }
    Raises FileNotFoundError with a clear message if any file is missing.
    """
    dicts = {}

    for key, path in DICT_PATHS.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dictionary file not found: '{path}'\n"
                f"Export the '{key.upper()}' tab from your Google Sheet "
                f"as a CSV and place it at that path."
            )

        df = pd.read_csv(path, header=None, dtype=str)

        # Pull first column, strip whitespace, drop blanks
        keywords = (
            df.iloc[:, 0]
            .dropna()
            .str.strip()
            .tolist()
        )
        keywords = [k for k in keywords if k]

        if not keywords:
            raise ValueError(
                f"Dictionary '{path}' is empty. "
                f"Make sure the CSV has one keyword per row."
            )

        dicts[key] = keywords

    return dicts


def load_skus(path: str) -> pd.DataFrame:
    """
    Load the portal-exported SKU CSV.
    Returns a DataFrame. Raises FileNotFoundError with guidance if missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"SKU file not found: '{path}'\n"
            f"Export from the portal and place it at that path."
        )

    df = pd.read_csv(path, dtype=str)
    df = df.fillna("")   # replace NaN with empty string throughout

    return df


# Single-word names that carry almost no food signal — these SKUs will score poorly
_DEGENERATE_NAMES = {
    "small", "medium", "large", "extra large", "xl",
    "chicken", "fish", "beef", "mutton", "prawn", "prawns",
    "vegetable", "veg", "egg", "seafood", "mixed", "mix",
    "regular", "special", "normal", "half", "full", "quarter",
}


def is_degenerate_name(name: str) -> bool:
    """Return True if the SKU name is a single generic word with no food context."""
    return name.strip().lower() in _DEGENERATE_NAMES


def build_sku_query(row: pd.Series, col_name: str, col_desc: str, col_cat: str) -> str:
    """
    Combine Name + Description + Category into one enriched query string.
    Separator is ' | ' so the model treats them as related but distinct fields.
    Category is last since it's unreliable — still provides a weak signal.

    Degenerate names (single generic words like 'Small', 'Chicken') are flagged
    in the caller — the query is still built so we get the best possible hint.
    """
    parts = []

    name = str(row.get(col_name, "")).strip()
    desc = str(row.get(col_desc, "")).strip()
    cat  = str(row.get(col_cat,  "")).strip()

    if name:
        parts.append(name)
    if desc:
        parts.append(desc)
    if cat:
        parts.append(cat)

    return " | ".join(parts) if parts else ""

def load_bt_gk_map(path: str) -> dict[str, list[str]]:
    """
    Load BT → GK mapping from pipe-delimited CSV.
    Format: basictype | Generic keywords (comma-separated in col 2)
    Returns {bt: [kw1, kw2, ...]}
    """
    if not os.path.exists(path):
        print(f"  Warning: bt_gk_map.csv not found at '{path}'. Falling back to full GK search.")
        return {}

    df = pd.read_csv(path, dtype=str).fillna('')
    df.columns = [c.strip().lower() for c in df.columns]

    result = {}
    for _, row in df.iterrows():
        bt  = str(row['basictype']).strip()
        gks = str(row['generic keywords']).strip()
        if not bt or not gks:
            continue
        result[bt] = [k.strip() for k in gks.split(',') if k.strip()]

    print(f"  Loaded BT→GK map: {len(result)} BT entries")
    return result