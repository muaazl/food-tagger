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

if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# ── Make sure src/ is on the path when running from project root ──
sys.path.insert(0, os.path.dirname(__file__))

from config import (
    get_sku_input_path, get_output_path, get_bt_gk_map_path, get_third_tag_name,
    CACHE_DIR, COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY,
    COL_GK, COL_BT, USE_RERANKER
)
from loader   import load_dictionaries, load_skus, build_sku_query, load_bt_gk_map, is_degenerate_name, build_descriptions, build_umbrella_from_training, augment_bt_gk_map_with_training, mine_umbrella_words_from_training
from embedder import load_model, embed_dictionary, embed_queries, load_reranker
from qdrant_manager import QdrantManager
from matcher  import tag_all_skus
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

    domain = results[0].get("region_status") is not None if results else True
    # Determine the status keys dynamically
    status_key = "region_status" if any("region_status" in r for r in results) else "category_status"
    
    fully_auto = sum(
        1 for r in results
        if r["gk_status"] == "AUTO"
        and r["bt_status"] == "AUTO"
        and r.get(status_key) == "AUTO"
    )

    needs_review = sum(
        1 for r in results
        if "LOW" not in (r["gk_status"], r["bt_status"], r.get(status_key))
        and "REVIEW" in (r["gk_status"], r["bt_status"], r.get(status_key))
    )

    needs_manual = sum(
        1 for r in results
        if "LOW" in (r["gk_status"], r["bt_status"], r.get(status_key))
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
    qdrant_manager = None
    try:
        # ── Optional cache wipe (domain-specific) ──────────────────────
        if args.clean:
            import glob
            import shutil
            # Only remove files belonging to the current domain
            pattern = os.path.join(CACHE_DIR, f"{args.domain}_*.pkl")
            removed = glob.glob(pattern)
            for f in removed:
                try:
                    os.remove(f)
                except OSError:
                    pass
            
            setfit_dir = os.path.join(CACHE_DIR, f"{args.domain}_setfit_encoder")
            if os.path.exists(setfit_dir):
                try:
                    shutil.rmtree(setfit_dir)
                    removed.append(setfit_dir)
                except OSError:
                    pass

            if removed:
                print(Fore.YELLOW + f"  --clean: removed {len(removed)} cached file(s)/dir(s) for domain '{args.domain}' from {CACHE_DIR}/")
            else:
                print(Fore.YELLOW + f"  --clean: no cached files found for domain '{args.domain}'")

        print(Fore.CYAN + Style.BRIGHT + f"\n╔══════════════════════════════════════╗")
        print(Fore.CYAN + Style.BRIGHT +   f"║     PickMe {args.domain.capitalize():<4}  —  SKU Tagger       ║")
        print(Fore.CYAN + Style.BRIGHT +   f"╚══════════════════════════════════════╝\n")

        start = time.time()

        # ── Step 1: Load dictionaries ──────────────────────────────
        print_section("Loading Dictionaries")
        dicts = load_dictionaries(args.domain)

        # ── Step 2: Load BT→GK Map (needed for descriptions) ──────
        print_section("Loading BT→GK Map")
        bt_gk_map_path = get_bt_gk_map_path(args.domain)
        bt_gk_map   = load_bt_gk_map(bt_gk_map_path)
        bt_gk_map   = augment_bt_gk_map_with_training(args.domain, bt_gk_map, dicts["gk"])
        # bt_gk_index is no longer built here, handled dynamically via qdrant/matcher
        for key, kws in dicts.items():
            print(f"  {key.upper():<8} {len(kws)} keywords")

        # ── Step 3: Build descriptions from CSV data ───────────────
        print_section("Building Descriptions")
        descriptions = build_descriptions(args.domain, bt_gk_map=bt_gk_map)
        umbrella     = build_umbrella_from_training(args.domain)
        descriptions["bt_to_gk_umbrella"] = umbrella
        print(f"  {len(descriptions['bt_descriptions'])} BT descriptions built from CSV")
        print(f"  {len(descriptions['third_tag_descriptions'])} third-tag labels loaded")
        if umbrella:
            print(f"  {len(umbrella)} BTs have mined umbrella GK tags")
        else:
            print(Fore.YELLOW + "  ⚠ No umbrella tags mined — training_data.csv may be absent or small")

        # ── Step 4: Load embedding model ───────────────────────────
        print_section("Loading Embedding Model")
        model = load_model()

        # ── Step 5: Load classifier ────────────────────────────────
        # ZeroShotClassifier embeds BT/Region descriptions at startup (cached).
        # If data/training_data.csv exists, automatically trains a
        # LogisticRegression on top of bge-m3 embeddings instead.
        # For market domain with SetFit, _active_model is the fine-tuned encoder.
        print_section("Loading Classifier")
        classifier = ZeroShotClassifier(model, domain=args.domain, descriptions=descriptions, cache_dir="cache", training_data_path=f"data/{args.domain}/training_data.csv", force_retrain=getattr(args, 'force_retrain', False))

        # ── Step 6: Embed dictionaries (with caching) ──────────────
        # IMPORTANT: use classifier._active_model (not raw `model`) so that
        # for market domain with SetFit, the GK/BT/third-tag dict embeddings
        # live in the same vector space as the SKU query embeddings.
        # For food domain (or market without SetFit), _active_model == model.
        print_section("Embedding & Indexing Dictionaries")
        embed_model = classifier._active_model
        from config import QDRANT_STORAGE_PATH
        os.makedirs(QDRANT_STORAGE_PATH, exist_ok=True)
        shared_client = QdrantClient(path=QDRANT_STORAGE_PATH, prefer_grpc=False)
        qdrant_manager = QdrantManager(args.domain, client=shared_client)
        
        dict_embeddings = {}
        for key, keywords in dicts.items():
            dict_embeddings[key] = embed_dictionary(
                embed_model, args.domain, key, keywords
            )
            qdrant_manager.upsert_tags(
                tags=keywords,
                dense_embs=dict_embeddings[key]["dense"],
                sparse_embs=dict_embeddings[key]["sparse"],
                dict_type=key
            )
            
        # ── Optional: Load Reranker ────────────────────────────────
        reranker = None
        if USE_RERANKER:
            reranker = load_reranker()

        # ── Step 7: Load SKUs ──────────────────────────────────────
        print_section("Loading SKUs")
        input_path = args.input or get_sku_input_path(args.domain)
        skus_df    = load_skus(input_path)
        print(f"  {len(skus_df)} SKUs loaded from: {input_path}")

        # ── Step 8: Build enriched query strings ───────────────────
        print_section("Building Queries")
        queries = [
            build_sku_query(row, COL_NAME, COL_DESCRIPTION, COL_INPUT_CATEGORY)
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
        # Use classifier._active_model
        query_embed_model = classifier._active_model
        query_embs_raw = embed_queries(query_embed_model, queries, domain=args.domain)
        
        # Format for tag_all_skus: list of {"dense": ..., "sparse": ...}
        query_embeddings = []
        if "dense" in query_embs_raw and len(query_embs_raw["dense"]) > 0:
            for i in range(len(queries)):
                query_embeddings.append({
                    "dense": query_embs_raw["dense"][i],
                    "sparse": query_embs_raw["sparse"][i]
                })

        # ── Step 8: Match against dictionaries ────────────────────
        print_section("Matching Tags")
        print("  Running classifier + similarity matching...")

        sku_names      = skus_df[COL_NAME].fillna("").astype(str).tolist()
        sku_categories = skus_df[COL_INPUT_CATEGORY].fillna("").astype(str).tolist() if COL_INPUT_CATEGORY in skus_df.columns else [""] * len(sku_names)
        sku_descs      = skus_df[COL_DESCRIPTION].fillna("").astype(str).tolist() \
                         if COL_DESCRIPTION in skus_df.columns else [""] * len(sku_names)

        umbrella_words = mine_umbrella_words_from_training(args.domain)

        tag_results = tag_all_skus(
            sku_names, sku_categories,
            query_embeddings, 
            qdrant_manager=qdrant_manager, 
            reranker=reranker,
            classifier=classifier,
            sku_descriptions=sku_descs
        )

        # ── Step 9: Merge & write output ──────────────────────────
        print_section("Writing Output")

        tags_df   = pd.DataFrame(tag_results)
        output_df = pd.concat([skus_df.reset_index(drop=True), tags_df], axis=1)

        output_path = args.output or get_output_path(args.domain)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        output_df.to_csv(output_path, index=False)

        print(f"  Saved to: {output_path}")
        print(f"\n  Output columns added:")
        print(f"    suggested_gk, gk_confidence, gk_status")
        print(f"    suggested_bt, bt_confidence, bt_status, bt_source")
        third_name = get_third_tag_name(args.domain)
        print(f"    suggested_{third_name.lower()}, {third_name.lower()}_confidence, {third_name.lower()}_status, {third_name.lower()}_source")

        # ── Summary ────────────────────────────────────────────────
        elapsed = time.time() - start
        print_summary(tag_results, elapsed)

        print(Fore.CYAN + f"\n  Next step: open {output_path} in Google Sheets")
        print(Fore.CYAN + f"  Filter by status columns to review. AUTO rows can go straight to portal.\n")

        # ── Training data hint ─────────────────────────────────────
        if not os.path.exists(classifier.TRAINING_DATA):
            print(Fore.YELLOW + f"  💡 Tip: Provide labeled training data to boost BT/{third_name} accuracy.")
            print(Fore.YELLOW + f"     Save a CSV to {classifier.TRAINING_DATA} with columns:")
            print(Fore.YELLOW + f"     Name, Description, Category, basictype, {third_name.lower()}")
            print(Fore.YELLOW + "     The classifier will auto-train on next run.\n")
    
    finally:
        # Properly close shared Qdrant connection to release file lock
        if qdrant_manager and hasattr(qdrant_manager, '_owns_client'):
            # Only close if we own the client; shared_client is closed separately
            pass
        if 'shared_client' in locals():
            try:
                shared_client.close()
            except Exception as e:
                print(Fore.YELLOW + f"  Warning: Error closing Qdrant connection: {e}")


# ─────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PickMe Food SKU Tagger")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete all cached .pkl files in cache/ before running (fresh start)"
    )
    parser.add_argument(
        "--force-retrain",
        action="store_true",
        help="Force retrain the classifier even if hashes match"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Force re-embed all dictionaries (use after adding new keywords)"
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input SKU CSV (default: data/<domain>/skus.csv)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to write tagged output CSV (default: output/<domain>_tagged_skus.csv)"
    )
    parser.add_argument(
        "--domain",
        type=str,
        choices=["food", "market"],
        default="food",
        help="Domain to run the tagger for (food or market)"
    )
    args = parser.parse_args()
    main(args)
