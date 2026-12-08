"""
Clean and normalize the dataset based on exploration findings.
"""

import re
import os
import pandas as pd
from datasets import Dataset, load_from_disk
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "data")


def clean_text(text: str) -> str:
    """Basic text normalization."""
    if not isinstance(text, str):
        return ""
    # Strip whitespace
    text = text.strip()
    # Replace multiple spaces/newlines with a single space
    text = re.sub(r"\s+", " ", text)
    # Add space before entity if stuck to a word (e.g., "invoice{{" -> "invoice {{")
    text = re.sub(r"(\w)(\{\{)", r"\1 \2", text)
    return text


def fix_entities(text: str) -> str:
    """Fix nested or malformed entity tags."""
    # Fix multiple opening braces like {{{{Account Category}}
    text = text.replace("{{{{", "{{")
    # Fix multiple closing braces like {{Account Category}}}}
    text = text.replace("}}}}", "}}")
    # Fix missing closing brace at the end of an entity
    text = re.sub(r"(\{\{[^\}]+)$", r"\1}}", text)
    return text


def process_dataset():
    print("Loading raw dataset...")
    ds = load_from_disk(os.path.join(DATA_DIR, "raw"))["train"]
    df = ds.to_pandas()

    print(f"Original rows: {len(df)}")

    # 1. Clean text
    print("Normalizing text...")
    df["instruction"] = df["instruction"].apply(clean_text)
    df["response"] = df["response"].apply(clean_text)

    # 2. Fix entity tags
    print("Fixing entity tags...")
    df["instruction"] = df["instruction"].apply(fix_entities)
    df["response"] = df["response"].apply(fix_entities)

    # 3. Drop unnecessary columns
    print("Dropping 'flags' column...")
    if "flags" in df.columns:
        df = df.drop(columns=["flags"])

    # Convert back to Dataset
    ds_clean = Dataset.from_pandas(df)
    
    out_dir = os.path.join(DATA_DIR, "processed")
    os.makedirs(out_dir, exist_ok=True)
    ds_clean.save_to_disk(out_dir)
    
    print(f"Cleaned dataset saved to {out_dir}. Final rows: {len(ds_clean)}")
    print(f"Columns: {ds_clean.column_names}")


if __name__ == "__main__":
    process_dataset()