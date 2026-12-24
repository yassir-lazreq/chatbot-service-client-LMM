"""Normalize and validate source examples.

This module is designed for a remote-first workflow:
  - Run once locally (CPU-only) or on the Vast.ai instance to produce cleaned data.
  - The output is deterministic and idempotent — can be re-run safely.
  - Preserves `{{Entity}}` placeholders; does NOT strip them.
  - Drops the dataset's linguistic `flags` column.

Typical pipeline usage:
    from src.data.clean import clean_examples
    df = clean_examples(raw_df)
    df.to_json("data/processed/cleaned.jsonl", orient="records", lines=True, force_ascii=False)
"""

import os
import re
import unicodedata

import pandas as pd


# ────────────────────────────────────────────────────────────────────
# Regex patterns
# ──────────────────────────────────────────────────────────────────
# Entity placeholders — must be preserved exactly
ENTITY_PATTERN = re.compile(r"\{\{.*?\}\}")

# Whitespace normalization
MULTI_WS = re.compile(r"\s+")

# Unicode normalization form (NFKC recommended for LLMs)
NFC = unicodedata.normalize


# ────────────────────────────────────────────────────────────────────
# Core cleaning functions
# ──────────────────────────────────────────────────────────────────


def _normalize_text(text: str) -> str:
    """Normalize a single text string.

    Steps:
      1. NFKC Unicode normalization
      2. Collapse multiple whitespace to single space
      3. Strip leading/trailing whitespace
    """
    text = NFC("NFKC", str(text))
    text = MULTI_WS.sub(" ", text)
    return text.strip()


def _preserve_entities(text: str) -> str:
    """Ensure `{{Entity}}` placeholders are not accidentally modified.

    Currently a no-op placeholder — kept for future extensions (e.g., entity
    normalization, entity count validation).
    """
    return text


# ────────────────────────────────────────────────────────────────────
# Public API
# ────────────────────────────────────────────────────────────────────


def clean_examples(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a raw DataFrame fresh from HF.

    Operations:
      - NFKC Unicode normalization on text columns
      - Whitespace collapsing
      - Strip null/empty rows
      - Remove exact duplicate (instruction, response) pairs
      - Drop the linguistic `flags` column (keeps text columns untouched)

    Args:
        df: Raw DataFrame with columns: flags, instruction, category, intent, response.

    Returns:
        Cleaned DataFrame with instruction/category/intent/response (+ optional
        extra columns such as `text` if already present).
    """
    if df is None or df.empty:
        raise ValueError("Input DataFrame is empty or None.")

    # Work on a copy to avoid mutating the original
    df = df.copy()

    # Drop the dataset's linguistic flags column (not used for training)
    df = df.drop(columns=["flags"], errors="ignore")

    # Normalize text columns
    for col in ["instruction", "response"]:
        if col in df.columns:
            df[col] = df[col].apply(_normalize_text)

    # Preserve entities (no-op currently, but explicit for clarity)
    for col in ["instruction", "response"]:
        if col in df.columns:
            df[col] = df[col].apply(_preserve_entities)

    # Remove rows where instruction or response is empty after normalization
    before = len(df)
    df = df.dropna(subset=["instruction", "response"])
    df = df[~df["instruction"].str.strip().eq("")]
    df = df[~df["response"].str.strip().eq("")]
    after = len(df)
    if after < before:
        print(f"[clean] Removed {before - after} rows with empty instructions/responses.")

    # Remove exact duplicate (instruction, response) pairs
    before = len(df)
    df = df.drop_duplicates(subset=["instruction", "response"], keep="first")
    after = len(df)
    if after < before:
        print(f"[clean] Removed {before - after} exact duplicate (instruction, response) pairs.")

    # Reset index
    df = df.reset_index(drop=True)

    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Check that DataFrame has the expected columns and non-empty text.

    Returns True if valid, False otherwise.
    """
    expected = {"instruction", "category", "intent", "response"}
    actual = set(df.columns)
    missing = expected - actual
    if missing:
        print(f"[clean] Schema mismatch: missing columns {missing}")
        return False
    if df["instruction"].isnull().any() or df["response"].isnull().any():
        print("[clean] Null values found in instruction or response")
        return False
    if (df["instruction"].str.strip() == "").any() or (df["response"].str.strip() == "").any():
        print("[clean] Empty strings found in instruction or response")
        return False
    return True


# ────────────────────────────────────────────────────────────────────
# CLI when run directly
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Clean Bitext dataset")
    parser.add_argument("--input", type=str, default=None, help="Path to input CSV (from HF)")
    parser.add_argument("--output", type=str, default=None, help="Path to write cleaned data")
    parser.add_argument("--as-jsonl", action="store_true", help="Write output as JSONL instead of CSV")

    args = parser.parse_args()

    # Load data
    if args.input and os.path.exists(args.input):
        df = pd.read_csv(args.input)
    else:
        # Try loading from the load module
        from src.data.load import load_bitext_dataset

        df = load_bitext_dataset("train")
        print(f"Loaded {len(df)} rows from HF dataset.")

    # Clean
    print(f"[clean] Starting with {len(df)} rows...")
    cleaned = clean_examples(df)
    print(f"[clean] Result: {len(cleaned)} rows after cleaning.")

    # Output
    if args.output:
        if args.as_jsonl:
            cleaned.to_json(args.output, orient="records", lines=True, force_ascii=False)
        else:
            cleaned.to_csv(args.output, index=False)
        print(f"💾 Wrote cleaned data to {args.output}")
    else:
        # Just print summary to stdout
        print(cleaned.columns.tolist())
        print(cleaned.head(3).to_string())
