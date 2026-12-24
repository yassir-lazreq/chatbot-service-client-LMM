"""Load the Bitext dataset from Hugging Face (or from a local cache).

Remote-first workflow:
  - Data preparation is CPU-only and can run locally once; the small processed
    JSONL splits are then uploaded to the GPU instance.
  - Or run directly on the remote instance after cloning the repo.

Key functions:
  - load_bitext_dataset(): Returns the raw split as a pandas DataFrame.
  - set_data_dir(): Configures the base data directory (respects .env DATA_DIR).
  - get_data_dir(): Returns the current base data directory.
"""

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from datasets import DatasetDict, load_dataset, load_from_disk

# ────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = os.getenv("DATA_DIR", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"


# ────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────


def set_data_dir(path: str):
    """Set the base data directory (overrides .env DATA_DIR)."""
    global DATA_DIR, RAW_DIR
    DATA_DIR = path
    RAW_DIR = os.path.join(path, "raw")


def get_data_dir() -> str:
    """Return the current base data directory."""
    return DATA_DIR


def load_bitext_dataset(split: str = "train", **kwargs):
    """Load the raw Bitext dataset from local cache or Hugging Face.

    Args:
        split: Split name to return. The source dataset only ships a "train"
            split; "validation"/"test" are created later by src.data.split.
        **kwargs: Passed to datasets.load_dataset() (e.g., trust_remote_code).

    Returns:
        A pandas DataFrame with columns: flags, instruction, category, intent,
        response.
    """
    loaded = None

    # 1. Try the local cache first (data/raw/, saved with Dataset.save_to_disk)
    local_ready = os.path.exists(os.path.join(RAW_DIR, "dataset_dict.json")) or os.path.isdir(
        os.path.join(RAW_DIR, "train")
    )
    if local_ready:
        log(f"📁 Loading dataset from local cache: {RAW_DIR}")
        loaded = load_from_disk(RAW_DIR)
    else:
        log(f"🌐 Downloading dataset from Hugging Face: {DATASET_NAME}")
        token = os.getenv("HF_TOKEN") or None
        loaded = load_dataset(DATASET_NAME, token=token, **kwargs)
        os.makedirs(RAW_DIR, exist_ok=True)
        loaded.save_to_disk(RAW_DIR)
        log(f"💾 Cached raw dataset to: {RAW_DIR}")

    # 2. Pick the requested split (local cache is a DatasetDict with "train")
    if isinstance(loaded, DatasetDict):
        ds = loaded[split] if split in loaded else loaded["train"]
    else:  # single Dataset
        ds = loaded

    # 3. Normalize to pandas DataFrame with expected columns
    df = ds.to_pandas() if hasattr(ds, "to_pandas") else pd.DataFrame(ds)

    required_cols = {"instruction", "category", "intent", "response"}
    actual_cols = set(df.columns)
    if not required_cols.issubset(actual_cols):
        rename_map = {}
        if "text" in actual_cols:
            rename_map["text"] = "instruction"
        if "label" in actual_cols:
            rename_map["label"] = "response"
        if rename_map:
            df = df.rename(columns=rename_map)
            actual_cols = set(df.columns)
        missing = required_cols - actual_cols
        if missing:
            raise ValueError(f"Dataset missing expected columns: {missing}")

    # 4. Cast types
    for col in ["flags", "category", "intent", "instruction", "response"]:
        if col in df.columns:
            df[col] = df[col].astype(str)

    return df


def log(msg: str):
    """Simple logging prefix for this module."""
    print(f"[load] {msg}")


# ────────────────────────────────────────────────────────────────────
# CLI when run directly
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load Bitext dataset from HF")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--output", type=str, default=None, help="Save DataFrame to CSV")
    args = parser.parse_args()

    df = load_bitext_dataset(args.split)
    print(f"✅ Loaded {args.split} split: {df.shape[0]} rows, {df.shape[1]} columns")
    print(df.head(2).to_string())

    if args.output:
        df.to_csv(args.output, index=False)
        print(f"💾 Saved to {args.output}")
