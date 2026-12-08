"""
Load the Bitext customer support dataset from Hugging Face.
"""

import os
from datasets import load_dataset
from dotenv import load_dotenv

load_dotenv()

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
DATA_DIR = os.getenv("DATA_DIR", "data")


def load_raw():
    """Load the full dataset. Returns a DatasetDict with 'train' split."""
    ds = load_dataset(DATASET_NAME)
    return ds


def save_raw(ds):
    """Save the raw dataset locally as parquet to avoid re-downloading."""
    out_dir = os.path.join(DATA_DIR, "raw")
    os.makedirs(out_dir, exist_ok=True)
    ds.save_to_disk(out_dir)
    print(f"Saved raw dataset to {out_dir}")


def load_from_disk():
    """Load the previously saved raw dataset."""
    out_dir = os.path.join(DATA_DIR, "raw")
    return load_dataset(out_dir)


if __name__ == "__main__":
    ds = load_raw()
    print(ds)
    print(f"\nColumns: {ds['train'].column_names}")
    print(f"Rows: {len(ds['train'])}")
    print(f"\nFirst example:\n{ds['train'][0]}")
    save_raw(ds)