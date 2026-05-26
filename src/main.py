# ─────────────────────────────────────────────────────────────
#  main.py  —  PickMe Food SKU Tagger
#
#  Usage:
#      cd pickme_sku_tagger
#      python src/main.py
#
#  Optional flags:
#      --refresh     Force re-embed all dictionaries (use after
#                    adding new keywords to a dict CSV)
#      --input PATH  Override the default SKU input CSV path
#      --output PATH Override the default output CSV path
# ─────────────────────────────────────────────────────────────

import os
import sys
import argparse
import time
import pandas as pd
from colorama import init, Fore, Style

# ── Make sure src/ is on the path when running from project root ──
sys.path.insert(0, os.path.dirname(__file__))

from config import (
    SKU_INPUT_PATH, OUTPUT_PATH,
    COL_NAME, COL_DESCRIPTION, COL_CATEGORY,
    COL_GK, COL_BT, COL_REGION,
)
from loader   import load_dictionaries, load_skus, build_sku_query, load_bt_gk_map, is_degenerate_name
from embedder import load_model, embed_dictionary, embed_queries
from matcher  import tag_all_skus, _build_bt_gk_index
from classifier import ZeroShotClassifier

init(autoreset=True)   # colorama — makes colours work on Windows too


# ─────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────

def print_header():
    print(Fore.CYAN + Style.BRIGHT + "\n╔══════════════════════════════════════╗")
    print(Fore.CYAN + Style.BRIGHT +   "║     PickMe Food  —  SKU Tagger       ║")
    print(Fore.CYAN + Style.BRIGHT +   "╚══════════════════════════════════════╝\n")


def print_section(title: str):
    print(Fore.YELLOW + f"\n── {title} " + "─" * (38 - len(title)))


def print_summary(results: list[dict], elapsed: float):
    total = len(results)

    fully_auto = sum(
        1 for r in results
        if r["gk_status"] == "AUTO"
        and r["bt_status"] == "AUTO"
        and r["region_status"] == "AUTO"
    )

    needs_review = sum(
        1 for r in results
        if "LOW" not in (r["gk_status"], r["bt_status"], r["region_status"])
        and "REVIEW" in (r["gk_status"], r["bt_status"], r["region_status"])
    )

    needs_manual = sum(
        1 for r in results
        if "LOW" in (r["gk_status"], r["bt_status"], r["region_status"])
    )

    # Classifier mode breakdown
    bt_sources = {}
    for r in results:
        src = r.get("bt_source", "unknown")
        bt_sources[src] = bt_sources.get(src, 0) + 1

    print(Fore.CYAN + Style.BRIGHT + "\n╔══════════════════════════════════════╗")
    print(Fore.CYAN + Style.BRIGHT +   "║              Summary                 ║")
    print(Fore.CYAN + Style.BRIGHT +   "╠══════════════════════════════════════╣")
    print(Fore.CYAN  + f"║  Total SKUs processed : {total:<14}║")
    print(Fore.GREEN + f"║  ✓ Fully auto-tagged  : {fully_auto:<6} ({fully_auto/total*100:5.1f}%)  ║")
    print(Fore.YELLOW + f"║  ⚠ Needs review       : {needs_review:<6} ({needs_review/total*100:5.1f}%)  ║")
    print(Fore.RED    + f"║  ✗ Manual required    : {needs_manual:<6} ({needs_manual/total*100:5.1f}%)  ║")
    print(Fore.CYAN  + Style.BRIGHT + "╠══════════════════════════════════════╣")
    print(Fore.CYAN  + f"║  BT classifier mode:                 ║")
    for src, count in sorted(bt_sources.items()):
        label = f"    {src}"
        print(Fore.CYAN + f"║  {label:<22}: {count:<13}║")
    print(Fore.CYAN  + f"║  Time elapsed         : {elapsed:<8.1f}s      ║")
    print(Fore.CYAN + Style.BRIGHT + "╚══════════════════════════════════════╝")


# ─────────────────────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────────────────────

def main(args):
    print_header()
    start = time.time()

    # ── Step 1: Load dictionaries ──────────────────────────────
    print_section("Loading Dictionaries")
    dicts = load_dictionaries()
    print_section("Loading BT→GK Map")
    bt_gk_map   = load_bt_gk_map("data/bt_gk_map.csv")
    bt_gk_index = _build_bt_gk_index(bt_gk_map, dicts["gk"])
    print(f"  {len(bt_gk_index)} BTs mapped to constrained GK pools")
    for key, kws in dicts.items():
        print(f"  {key.upper():<8} {len(kws)} keywords")

    # ── Step 2: Load embedding model ───────────────────────────
    print_section("Loading Embedding Model")
    model = load_model()

    # ── Step 3: Load classifier ────────────────────────────────
    # ZeroShotClassifier embeds BT/Region descriptions at startup (cached).
    # If data/training_data.csv exists, automatically trains a
    # LogisticRegression on top of bge-m3 embeddings instead.
    print_section("Loading Classifier")
    classifier = ZeroShotClassifier(model, cache_dir="cache")

    # ── Step 4: Embed dictionaries (with caching) ──────────────
    print_section("Embedding Dictionaries")
    dict_embeddings = {}
    for key, keywords in dicts.items():
        dict_embeddings[key] = embed_dictionary(
            model, key, keywords,
            force_refresh=args.refresh
        )

    # ── Step 5: Load SKUs ──────────────────────────────────────
    print_section("Loading SKUs")
    input_path = args.input or SKU_INPUT_PATH
    skus_df    = load_skus(input_path)
    print(f"  {len(skus_df)} SKUs loaded from: {input_path}")

    # ── Step 6: Build enriched query strings ───────────────────
    print_section("Building Queries")
    queries = [
        build_sku_query(row, COL_NAME, COL_DESCRIPTION, COL_CATEGORY)
        for _, row in skus_df.iterrows()
    ]

    blank_count = sum(1 for q in queries if not q)
    if blank_count:
        print(Fore.RED + f"  ⚠ {blank_count} SKUs have no name/description/category — will score low")

    degen_names = [
        skus_df[COL_NAME].iloc[i] for i, q in enumerate(queries)
        if is_degenerate_name(str(skus_df[COL_NAME].iloc[i]))
    ]
    if degen_names:
        print(Fore.YELLOW + f"  ⚠ {len(degen_names)} SKUs have generic single-word names (low confidence expected):")
        for n in degen_names:
            print(Fore.YELLOW + f"      - {n}")

    # ── Step 7: Embed all SKU queries (batched) ────────────────
    print_section("Embedding SKUs")
    print(f"  Encoding {len(queries)} queries...")
    query_embeddings = embed_queries(model, queries)

    # ── Step 8: Match against dictionaries ────────────────────
    print_section("Matching Tags")
    print("  Running classifier + similarity matching...")

    sku_names      = skus_df[COL_NAME].fillna("").astype(str).tolist()
    sku_categories = skus_df[COL_CATEGORY].fillna("").astype(str).tolist()
    sku_descs      = skus_df[COL_DESCRIPTION].fillna("").astype(str).tolist() \
                     if COL_DESCRIPTION in skus_df.columns else [""] * len(sku_names)

    tag_results = tag_all_skus(
        sku_names, sku_categories,
        query_embeddings, dict_embeddings, dicts,
        bt_gk_index=bt_gk_index,
        classifier=classifier,
        sku_descriptions=sku_descs,
    )

    # ── Step 9: Merge & write output ──────────────────────────
    print_section("Writing Output")

    tags_df   = pd.DataFrame(tag_results)
    output_df = pd.concat([skus_df.reset_index(drop=True), tags_df], axis=1)

    output_path = args.output or OUTPUT_PATH
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    output_df.to_csv(output_path, index=False)

    print(f"  Saved to: {output_path}")
    print(f"\n  Output columns added:")
    print(f"    suggested_gk, gk_confidence, gk_status")
    print(f"    suggested_bt, bt_confidence, bt_status, bt_source")
    print(f"    suggested_region, region_confidence, region_status, region_source")

    # ── Summary ────────────────────────────────────────────────
    elapsed = time.time() - start
    print_summary(tag_results, elapsed)

    print(Fore.CYAN + f"\n  Next step: open {output_path} in Google Sheets")
    print(Fore.CYAN + f"  Filter by status columns to review. AUTO rows can go straight to portal.\n")

    # ── Training data hint ─────────────────────────────────────
    if not os.path.exists(classifier.TRAINING_DATA):
        print(Fore.YELLOW + "  💡 Tip: Provide labeled training data to boost BT/Region accuracy.")
        print(Fore.YELLOW + "     Save a CSV to data/training_data.csv with columns:")
        print(Fore.YELLOW + "     Name, Description, Category, basictype, region")
        print(Fore.YELLOW + "     The classifier will auto-train on next run.\n")


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PickMe Food SKU Tagger")
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-embed all dictionaries (use after adding new keywords)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input SKU CSV (default: data/skus.csv)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write tagged output CSV (default: output/tagged_skus.csv)"
    )
    args = parser.parse_args()
    main(args)
