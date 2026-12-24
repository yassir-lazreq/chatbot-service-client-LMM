"""Create reproducible train, validation, and test JSONL splits.

Designed for remote-first workflow:
  - Run once locally (CPU-only) or on the Vast.ai instance after data is
    cleaned and formatted.
  - Output JSONL files are small (~35 MB) and uploaded to the remote instance.
  - Stratified by `intent` (not `category`, which is imbalanced).

Output files:
  - data/processed/train.jsonl       (80% of data)
  - data/processed/validation.jsonl  (10% of data — used for early stopping)
  - data/processed/test.jsonl        (10% of data — held out for final evaluation)
"""

import json
import os
import random
from typing import Dict, List

import pandas as pd


# ────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────
SPLIT_RATIOS = {"train": 0.8, "validation": 0.1, "test": 0.1}
DEFAULT_SEED = 42


# ────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────


def _split_group(indices: List[int], ratios: Dict[str, float], rng: random.Random):
    """Split one intent group's indices into train/validation/test."""
    indices = list(indices)
    rng.shuffle(indices)
    n = len(indices)
    if n < 3:
        return indices, [], []

    n_val = max(1, int(round(n * ratios["validation"])))
    n_test = max(1, int(round(n * ratios["test"])))
    while n_val + n_test >= n:
        if n_val >= n_test and n_val > 1:
            n_val -= 1
        elif n_test > 1:
            n_test -= 1
        else:
            break

    n_train = n - n_val - n_test
    return (
        indices[:n_train],
        indices[n_train : n_train + n_val],
        indices[n_train + n_val :],
    )


def split_and_write(
    df: pd.DataFrame,
    output_dir: str = "data/processed",
    ratios: Dict[str, float] = SPLIT_RATIOS,
    seed: int = DEFAULT_SEED,
    intent_col: str = "intent",
) -> Dict[str, str]:
    """Split a DataFrame into train/validation/test JSONL files.

    Stratification is by `intent_col` to ensure every intent appears in
    all three splits. Tiny intents (<3 rows) go entirely to train.

    Args:
        df: DataFrame with at least the `intent_col` and the fields
            (instruction, response, optional category/text).
        output_dir: Directory to write the three .jsonl files into.
        ratios: Dict mapping split name to ratio. Must sum to 1.0.
        seed: Random seed for reproducibility.
        intent_col: Column name to use for stratification.

    Returns:
        Dict mapping split name to the file path that was written.
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty or None.")

    total = sum(ratios.values())
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0; got {total}")
    for name in ("train", "validation", "test"):
        if name not in ratios:
            raise ValueError(f"Missing split ratio for: {name}")

    os.makedirs(output_dir, exist_ok=True)

    df = df.copy().reset_index(drop=True)
    rng = random.Random(seed)

    # Stratify by intent so every split covers all 27 intents
    train_idx: List[int] = []
    val_idx: List[int] = []
    test_idx: List[int] = []

    if intent_col in df.columns:
        groups = df.groupby(intent_col, sort=True).groups
        for _, group_indices in groups.items():
            tr, va, te = _split_group(list(group_indices), ratios, rng)
            train_idx.extend(tr)
            val_idx.extend(va)
            test_idx.extend(te)
    else:
        tr, va, te = _split_group(list(range(len(df))), ratios, rng)
        train_idx, val_idx, test_idx = tr, va, te

    # Shuffle within each split for deterministic output order
    for idx_list in (train_idx, val_idx, test_idx):
        rng.shuffle(idx_list)

    splits: Dict[str, List[Dict]] = {"train": [], "validation": [], "test": []}
    for split_name, idx_list in (
        ("train", train_idx),
        ("validation", val_idx),
        ("test", test_idx),
    ):
        for idx in idx_list:
            rec = df.iloc[idx].to_dict()
            # Convert numpy scalars / NaN into JSON-safe Python values
            clean_rec = {}
            for key, value in rec.items():
                if hasattr(value, "item"):
                    value = value.item()
                if isinstance(value, float) and pd.isna(value):
                    value = ""
                clean_rec[key] = value
            splits[split_name].append(clean_rec)

    # Write JSONL files
    file_paths: Dict[str, str] = {}
    for split_name, records in splits.items():
        filepath = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(filepath, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        file_paths[split_name] = filepath
        print(f"📝 Wrote {len(records)} rows to {filepath}")

    n = len(df)
    print(f"✅ Split complete (seed={seed}):")
    print(f"   train: {len(splits['train'])} rows ({len(splits['train'])/n:.1%})")
    print(f"   val:   {len(splits['validation'])} rows ({len(splits['validation'])/n:.1%})")
    print(f"   test:  {len(splits['test'])} rows ({len(splits['test'])/n:.1%})")

    # Brief intent coverage check
    if intent_col in df.columns:
        print("\n📊 Intent coverage (per split):")
        for split_name in ["train", "validation", "test"]:
            intents = {rec.get(intent_col) for rec in splits[split_name] if intent_col in rec}
            print(f"   {split_name:10s}: {len(intents):3d} unique intents")

    return file_paths


# ────────────────────────────────────────────────────────────────────
# CLI when run directly
# ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split dataset into train/validation/test JSONL")
    parser.add_argument("--input", type=str, default=None, help="Path to input CSV, JSON or JSONL")
    parser.add_argument("--output", type=str, default="data/processed", help="Output directory for JSONL files")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument("--intent-col", type=str, default="intent", help="Column to stratify by")

    args = parser.parse_args()

    # Load input data as a DataFrame
    if args.input and os.path.exists(args.input):
        if args.input.endswith(".jsonl"):
            with open(args.input, "r", encoding="utf-8") as f:
                df = pd.DataFrame([json.loads(line) for line in f if line.strip()])
        elif args.input.endswith(".json"):
            with open(args.input, "r", encoding="utf-8") as f:
                obj = json.load(f)
            df = pd.DataFrame(obj if isinstance(obj, list) else [obj])
        else:
            df = pd.read_csv(args.input)
    else:
        # Full pipeline: load → clean → format → split
        from src.data.load import load_bitext_dataset
        from src.data.clean import clean_examples
        from src.data.format import format_dataframe

        df = load_bitext_dataset("train")
        df = clean_examples(df)
        df = format_dataframe(df)
        print(f"Loaded {len(df)} cleaned + formatted examples from HF.")

    file_paths = split_and_write(
        df=df,
        output_dir=args.output,
        seed=args.seed,
        intent_col=args.intent_col,
    )
    print(f"\nFiles generated: {file_paths}")
