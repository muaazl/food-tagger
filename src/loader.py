# ─────────────────────────────────────────────────────────────
#  loader.py  —  Load keyword dictionaries from CSV files
# ─────────────────────────────────────────────────────────────

import os
import pandas as pd
from collections import Counter
from config import get_dict_paths


def load_dictionaries(domain: str) -> dict[str, list[str]]:
    """
    Load all three keyword dictionaries from their CSV files based on domain.
    Each CSV has one keyword per row with no header.
    Returns a dict: { "gk": [...], "bt": [...], "region"/"category": [...] }
    Raises FileNotFoundError with a clear message if any file is missing.
    """
    dicts = {}
    dict_paths = get_dict_paths(domain)

    for key, path in dict_paths.items():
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

    print(f"  Loaded BT->GK map: {len(result)} BT entries")
    return result

def build_descriptions(domain: str, bt_gk_map: dict = None) -> dict:
    """
    Builds BT and third-tag descriptions purely from CSV data.
    No hardcoded JSON files required.

    BT descriptions: '<BT name>: keyword1, keyword2, ...' (using bt_gk_map).
                     Falls back to BT name alone if the map has no keywords.
    Third-tag descriptions: label name used as-is (region/category names are
                            self-descriptive enough for zero-shot similarity).
    Third-tag overrides: empty — overrides were hand-tuned quirks that the
                         trained classifier no longer needs.
    bt_to_gk_umbrella: empty here — populated by build_umbrella_from_training()
                       and merged in main.py after the map is built.
    """
    base_dir = os.path.join("data", domain)

    # ── BT descriptions ───────────────────────────────────────────
    bt_descriptions = {}
    bt_csv = os.path.join(base_dir, "dict_bt.csv")
    if os.path.exists(bt_csv):
        df_bt = pd.read_csv(bt_csv, header=None, dtype=str)
        bt_labels = df_bt.iloc[:, 0].dropna().str.strip().tolist()
        bt_labels = [b for b in bt_labels if b]
        for bt in bt_labels:
            if bt_gk_map:
                keywords = bt_gk_map.get(bt, [])[:8]
                bt_descriptions[bt] = f"{bt}: {', '.join(keywords)}" if keywords else bt
            else:
                bt_descriptions[bt] = bt

    # ── Third-tag descriptions ────────────────────────────────────
    third_tag_descriptions = {}
    third_tag_key = "region" if domain == "food" else "category"
    third_tag_csv = os.path.join(base_dir, f"dict_{third_tag_key}.csv")
    if os.path.exists(third_tag_csv):
        df_tt = pd.read_csv(third_tag_csv, header=None, dtype=str)
        tt_labels = df_tt.iloc[:, 0].dropna().str.strip().tolist()
        for label in tt_labels:
            if label:
                third_tag_descriptions[label] = label

    return {
        "bt_descriptions":       bt_descriptions,
        "third_tag_descriptions": third_tag_descriptions,
        "third_tag_overrides":   {},   # no more hand-coded overrides
        "bt_to_gk_umbrella":     {},   # filled by build_umbrella_from_training()
    }


def build_umbrella_from_training(domain: str, threshold: float = 0.60) -> dict:
    """
    Mines training_data.csv to discover which GK tags reliably co-occur
    with each BT (frequency >= threshold across all SKUs with that BT).
    These become the "guaranteed" umbrella tags, replacing the hardcoded
    bt_to_gk_umbrella.json.

    Example: if 95% of 'Iced Coffee' SKUs carry the GK tag 'Beverage',
    it is emitted as an umbrella tag for every new Iced Coffee SKU.

    Returns {} if training data does not exist yet (zero-shot fallback).
    """
    training_path = os.path.join("data", domain, "training_data.csv")
    if not os.path.exists(training_path):
        return {}

    try:
        df = pd.read_csv(training_path, dtype=str).fillna("")

        if "basictype" not in df.columns or "Generic keywords" not in df.columns:
            return {}

        df = df[
            (df["basictype"].str.strip() != "") &
            (df["Generic keywords"].str.strip() != "")
        ].copy()

        umbrella: dict[str, list[str]] = {}

        for bt, group in df.groupby("basictype"):
            bt = bt.strip()
            n = len(group)
            if n < 5:          # need at least 5 examples to be meaningful
                continue

            tag_counts: Counter = Counter()
            for tags_str in group["Generic keywords"]:
                for tag in tags_str.split(","):
                    tag = tag.strip()
                    if tag:
                        tag_counts[tag] += 1

            # Tags that appear in >= threshold fraction of SKUs for this BT
            common = [
                tag for tag, cnt in tag_counts.items()
                if cnt / n >= threshold
            ]
            # Sort by descending frequency so the most reliable tag comes first
            common.sort(key=lambda t: -tag_counts[t])

            if common:
                umbrella[bt] = common

        print(f"  [Umbrella] Mined umbrella tags for {len(umbrella)} BTs "
              f"from {len(df)} training rows (threshold={threshold:.0%})")
        return umbrella

    except Exception as e:
        print(f"  ⚠ build_umbrella_from_training failed: {e}")
        return {}


def augment_bt_gk_map_with_training(domain: str, bt_gk_map: dict[str, list[str]], gk_dict_list: list[str]) -> dict[str, list[str]]:
    """
    Augment the BT->GK map with all co-occurrences of basictype and Generic keywords
    found in training_data.csv. Only keeps keywords that exist in the GK dictionary.
    """
    training_path = os.path.join("data", domain, "training_data.csv")
    if not os.path.exists(training_path):
        return bt_gk_map

    # Create a set of valid GK keywords (case-insensitive keys for fast lookup)
    gk_set = {k.strip().lower(): k.strip() for k in gk_dict_list}

    # Deep copy the map to avoid mutating input in unexpected ways
    augmented = {k: list(v) for k, v in bt_gk_map.items()}

    try:
        import pandas as pd
        df = pd.read_csv(training_path, dtype=str).fillna("")
        if "basictype" in df.columns and "Generic keywords" in df.columns:
            for bt, group in df.groupby("basictype"):
                bt_stripped = bt.strip()
                if not bt_stripped:
                    continue
                
                # Find current keywords for this BT
                # We'll keep them as a set of lowercase strings to avoid duplicates
                current_kws_lower = {kw.lower() for kw in augmented.get(bt_stripped, [])}
                current_list = augmented.setdefault(bt_stripped, [])

                for tags_str in group["Generic keywords"]:
                    for tag in tags_str.split(","):
                        tag_stripped = tag.strip()
                        if not tag_stripped:
                            continue
                        tag_lower = tag_stripped.lower()
                        # If tag is in the GK dictionary and not already in our list for this BT
                        if tag_lower in gk_set and tag_lower not in current_kws_lower:
                            # Add the original cased tag from the GK dictionary to preserve casing
                            current_list.append(gk_set[tag_lower])
                            current_kws_lower.add(tag_lower)
                            
        print(f"  [Loader] Augmented BT->GK map with training data co-occurrences.")
    except Exception as e:
        print(f"  ⚠ Failed to augment BT->GK map from training data: {e}")

    return augmented


def mine_umbrella_words_from_training(domain: str, min_bts: int = 10, max_match_frac: float = 0.30) -> set[str]:
    """
    Mine the training data to dynamically discover generic/umbrella category words
    (e.g., 'seafood', 'beverage', 'desserts') that appear across many different Basic Types
    but are rarely present in the raw SKU names.
    
    Returns a set of lowercase words.
    """
    training_path = os.path.join("data", domain, "training_data.csv")
    if not os.path.exists(training_path):
        return set()

    try:
        import pandas as pd
        from collections import defaultdict
        df = pd.read_csv(training_path, dtype=str).fillna("")
        if "basictype" not in df.columns or "Generic keywords" not in df.columns or "Name" not in df.columns:
            return set()

        word_bt_count = defaultdict(set)
        word_total = defaultdict(int)
        word_sku_match = defaultdict(int)

        for _, row in df.iterrows():
            name_words = {
                w.strip().translate(str.maketrans("", "", "-&'")).lower()
                for w in str(row["Name"]).split()
            }
            gks = [t.strip().lower() for t in str(row["Generic keywords"]).split(",") if t.strip()]
            bt = str(row["basictype"]).strip()
            
            for gk in gks:
                gk_words = {
                    w.strip().translate(str.maketrans("", "", "-&'")).lower()
                    for w in gk.split()
                }
                for w in gk_words:
                    if not w:
                        continue
                    word_total[w] += 1
                    if bt:
                        word_bt_count[w].add(bt)
                    if w in name_words:
                        word_sku_match[w] += 1

        umbrella_words = set()
        for w, bts in word_bt_count.items():
            n_bts = len(bts)
            total = word_total[w]
            match_frac = word_sku_match[w] / total if total > 0 else 0
            if n_bts >= min_bts and match_frac < max_match_frac:
                umbrella_words.add(w)

        print(f"  [Loader] Dynamically mined {len(umbrella_words)} umbrella category words from training data.")
        return umbrella_words

    except Exception as e:
        print(f"  ⚠ mine_umbrella_words_from_training failed: {e}")
        return set()
