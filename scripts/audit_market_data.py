"""
audit_market_data.py - Quick distribution report for market training_data.csv.

Run from the project root:
    python scripts/audit_market_data.py
"""

import os
import sys
import pandas as pd
from collections import Counter

TRAINING_PATH = os.path.join("data", "food", "training_data.csv")
SEP = "=" * 60
SEP2 = "-" * 50


def fmt_dist(series: pd.Series, label: str):
    counts = series.value_counts()
    print(f"\n{SEP2}")
    print(f"  {label} Distribution")
    print(SEP2)
    print(f"  Unique classes : {len(counts)}")
    print(f"  Total samples  : {counts.sum()}")
    print(f"  Min  / class   : {counts.min()}")
    print(f"  Mean / class   : {counts.mean():.1f}")
    print(f"  Median / class : {counts.median():.0f}")
    print(f"  Max  / class   : {counts.max()}")

    bins = [(1, 5), (6, 10), (11, 20), (21, 50), (51, 9999)]
    print(f"\n  Samples/class buckets:")
    for lo, hi in bins:
        n = int(((counts >= lo) & (counts <= hi)).sum())
        label_str = f"{lo}-{hi}" if hi < 9999 else f"{lo}+"
        bar = "#" * min(n, 40)
        print(f"    [{label_str:>6}]  {n:4d} classes  {bar}")

    print(f"\n  Bottom 10 (fewest samples):")
    for cls, cnt in counts.tail(10).items():
        print(f"    {cnt:4d}  {cls}")

    print(f"\n  Top 10 (most samples):")
    for cls, cnt in counts.head(10).items():
        print(f"    {cnt:4d}  {cls}")


def main():
    if not os.path.exists(TRAINING_PATH):
        print(f"Not found: {TRAINING_PATH}")
        sys.exit(1)

    df = pd.read_csv(TRAINING_PATH, dtype=str).fillna("")
    print(f"\n{SEP}")
    print(f"  Market Training Data Audit")
    print(f"  File : {TRAINING_PATH}")
    print(f"  Rows : {len(df)}")
    print(f"  Cols : {list(df.columns)}")
    print(SEP)

    # BT
    if "basictype" in df.columns:
        bt = df[df["basictype"].str.strip() != ""]["basictype"].str.strip()
        fmt_dist(bt, "Basic Type (BT)")
        threshold = 30
        bt_counts = bt.value_counts()
        n_below = int((bt_counts < threshold).sum())
        pct = 100 * n_below / bt.nunique()
        mean_spc = bt_counts.mean()
        print(f"\n  --> {n_below}/{bt.nunique()} BT classes ({pct:.0f}%) have < {threshold} samples")
        print(f"  --> Mean samples/class: {mean_spc:.1f}")
        if mean_spc < threshold:
            print("  --> VERDICT: SetFit recommended")
        else:
            print("  --> VERDICT: LogReg is sufficient")
    else:
        print("  WARNING: No 'basictype' column found")

    # Category (use lowercase 'category' col which has cleaner data)
    cat_col = "category" if "category" in df.columns else "Category"
    if cat_col in df.columns:
        cat = df[df[cat_col].str.strip() != ""][cat_col].str.strip()
        fmt_dist(cat, f"Category (col='{cat_col}')")
    else:
        print("  WARNING: No 'category' column found")

    # GK tags
    if "Generic keywords" in df.columns:
        all_tags = []
        for cell in df["Generic keywords"]:
            all_tags.extend([t.strip() for t in str(cell).split(",") if t.strip()])
        tag_counts = Counter(all_tags)
        print(f"\n{SEP2}")
        print(f"  Generic Keywords")
        print(SEP2)
        print(f"  Unique GK tags : {len(tag_counts)}")
        print(f"  Total tag-uses : {sum(tag_counts.values())}")
        print(f"  Avg GK / SKU   : {sum(tag_counts.values()) / len(df):.1f}")

    print(f"\n{SEP}\n")


if __name__ == "__main__":
    main()
