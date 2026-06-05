"""
train_setfit_market.py  -  Fine-tune a sentence transformer for the market BT classifier.

Audit findings:
  - 9142 training rows, 1530 BT classes, mean 6.0 samples/class (median: 2)
  - 96% of BT classes have < 30 samples -> classic few-shot regime
  - Category has 15 classes, well-sampled -> standard LogReg handles it fine
  - So we only fine-tune for BT prediction.

SetFit strategy:
  - Uses contrastive (cosine similarity) loss on sentence pairs per class
  - After fine-tuning, saves the encoder to cache/market_setfit_encoder/
  - At inference time, classifier.py loads this encoder instead of vanilla bge-m3
  - The same encoder is used for GK/BT dict embeddings (main.py) so vector spaces match

Base model options:
  - BAAI/bge-small-en-v1.5  (33M params)  ~1-2 hours on i5-12th-gen CPU  [DEFAULT]
  - BAAI/bge-m3             (570M params)  ~8-12 hours on CPU, much better quality
  Use --base-model BAAI/bge-m3 if you're happy to leave it overnight.

Batching:
  SetFit training already runs in mini-batches internally (--batch-size, default 16).
  Lower batch size if you get out-of-memory errors; raise it to go faster if RAM allows.

Run from the project root:
    python scripts/train_setfit_market.py              # full run, bge-small (1-2 hrs)
    python scripts/train_setfit_market.py --quick       # smoke test (~2 min)
    python scripts/train_setfit_market.py --base-model BAAI/bge-m3  # overnight
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
TRAINING_PATH  = os.path.join("data", "market", "training_data.csv")
ENCODER_OUTDIR = os.path.join("cache", "market_setfit_encoder")
DEFAULT_MODEL  = "BAAI/bge-small-en-v1.5"  # 33M params, fast on CPU
FULL_EPOCHS    = 1          # SetFit needs very few epochs (pairs are exhausted quickly)
FULL_PAIRS     = 20         # sentence pairs sampled per class (SetFit default)
QUICK_EPOCHS   = 1
QUICK_PAIRS    = 5
MIN_SAMPLES    = 2          # drop BT classes with fewer than this many samples


# ---------------------------------------------------------------------------
# Helper: build query string  (mirrors loader.build_sku_query)
# ---------------------------------------------------------------------------
def build_query(row: pd.Series) -> str:
    parts = []
    for col in ("Name", "Description", "category", "Category"):
        val = str(row.get(col, "")).strip()
        if val and val.lower() not in ("nan", "none", ""):
            parts.append(val)
    return " | ".join(parts) if parts else str(row.get("Name", ""))



# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train SetFit encoder for market BT classification")
    parser.add_argument("--quick",       action="store_true",  help="Smoke-test mode: 1 epoch, 5 pairs/class (~2 min)")
    parser.add_argument("--base-model",  default=DEFAULT_MODEL, help=f"HuggingFace model ID to fine-tune (default: {DEFAULT_MODEL})")
    parser.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                        help="Drop BT classes with fewer than this many training examples")
    parser.add_argument("--batch-size",  type=int, default=16,
                        help="Training batch size. Lower if CPU RAM is tight, raise to go faster (default: 16)")
    args = parser.parse_args()

    # -- Check setfit is installed ----------------------------------------
    try:
        from setfit import SetFitModel, Trainer, TrainingArguments
        from datasets import Dataset
    except ImportError:
        print("\nERROR: setfit and/or datasets package not installed.")
        print("Run:  pip install setfit datasets")
        sys.exit(1)

    print("\n" + "="*60)
    print("  SetFit Training - Market BT Classifier")
    print("="*60)
    print(f"  Base model   : {args.base_model}")
    print(f"  Mode         : {'QUICK (smoke-test)' if args.quick else 'FULL (overnight)'}")
    print(f"  Min samples  : {args.min_samples}")
    print()

    # -- Load training data ------------------------------------------------
    if not os.path.exists(TRAINING_PATH):
        print(f"ERROR: Training data not found at {TRAINING_PATH}")
        sys.exit(1)

    df = pd.read_csv(TRAINING_PATH, dtype=str).fillna("")
    df = df[df["basictype"].str.strip() != ""].copy()
    df["basictype"] = df["basictype"].str.strip()

    # Build query strings
    df["query"] = df.apply(build_query, axis=1)
    df = df[df["query"].str.strip() != ""]

    # Drop classes with fewer than min_samples examples
    counts = df["basictype"].value_counts()
    valid_classes = counts[counts >= args.min_samples].index
    df_filtered = df[df["basictype"].isin(valid_classes)].copy()

    dropped = df["basictype"].nunique() - len(valid_classes)
    print(f"  Total rows         : {len(df)}")
    print(f"  BT classes (raw)   : {df['basictype'].nunique()}")
    print(f"  Dropped classes    : {dropped}  (< {args.min_samples} samples)")
    print(f"  BT classes (train) : {len(valid_classes)}")
    print(f"  Training rows      : {len(df_filtered)}")
    print()

    # -- Train/test split (80/20 stratified where possible) ----------------
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    label_enc = LabelEncoder()
    label_enc.fit(df_filtered["basictype"])
    y = label_enc.transform(df_filtered["basictype"])

    # Stratified split only works if all classes have >= 2 samples
    # For classes with 1 sample, put them in train only
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            df_filtered["query"].tolist(), y.tolist(),
            test_size=0.15, random_state=42, stratify=y
        )
    except ValueError:
        # Some classes have only 1 sample — can't stratify
        X_train, X_test, y_train, y_test = train_test_split(
            df_filtered["query"].tolist(), y.tolist(),
            test_size=0.15, random_state=42
        )

    print(f"  Train size : {len(X_train)}")
    print(f"  Test  size : {len(X_test)}")
    print()

    # -- Build HuggingFace Dataset -----------------------------------------
    train_dataset = Dataset.from_dict({
        "text":  X_train,
        "label": y_train,
    })

    # -- Load SetFit model -------------------------------------------------
    print(f"  Loading base model: {args.base_model} ...")
    model = SetFitModel.from_pretrained(
        args.base_model,
        labels=label_enc.classes_.tolist(),
    )

    # -- Training arguments ------------------------------------------------
    num_epochs      = QUICK_EPOCHS if args.quick else FULL_EPOCHS
    num_iterations  = QUICK_PAIRS  if args.quick else FULL_PAIRS  # pairs per class

    # Rough timing estimate for the user
    is_large_model = "bge-m3" in args.base_model or "large" in args.base_model
    if not args.quick:
        est = "~8-12 hours on CPU" if is_large_model else "~1-2 hours on CPU (i5-12th gen)"
        print(f"  Estimated training time : {est}")
        print(f"  Tip: use --batch-size 8 if you run out of RAM, or --batch-size 32 to go faster")
        print()

    training_args = TrainingArguments(
        output_dir=ENCODER_OUTDIR,
        num_epochs=num_epochs,
        num_iterations=num_iterations,
        batch_size=args.batch_size,
        body_learning_rate=2e-5,
        head_learning_rate=1e-2,
        seed=42,
        report_to="none",
    )

    # -- Train -------------------------------------------------------------
    print(f"  Training  ({num_epochs} epoch(s), {num_iterations} pairs/class, batch={args.batch_size}) ...")
    print(f"  This may take a while on CPU. Go grab a coffee.")
    print()

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
    )
    trainer.train()

    # -- Quick eval on held-out set ----------------------------------------
    print("\n  Evaluating on held-out test set...")
    test_dataset = Dataset.from_dict({
        "text":  X_test,
        "label": y_test,
    })
    metrics = trainer.evaluate(test_dataset)
    print(f"  Metrics: {metrics}")

    # -- Save the fine-tuned encoder ---------------------------------------
    os.makedirs(ENCODER_OUTDIR, exist_ok=True)
    model.save_pretrained(ENCODER_OUTDIR)

    # Also save the label encoder so classifier.py can load it
    import joblib
    joblib.dump(label_enc, os.path.join(ENCODER_OUTDIR, "label_encoder.pkl"))

    print(f"\n  Saved fine-tuned model  --> {ENCODER_OUTDIR}")
    print(f"  Saved label encoder     --> {ENCODER_OUTDIR}/label_encoder.pkl")
    print()
    print("  Next steps:")
    print("    1. Delete cache/market_classifier_model.pkl  (forces classifier.py to retrain the head)")
    print("    2. Run the main pipeline:  python src/main.py --domain market")
    print("       The classifier will auto-detect the fine-tuned encoder and use it.")
    print()


if __name__ == "__main__":
    main()
