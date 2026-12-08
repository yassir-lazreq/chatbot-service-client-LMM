"""
Format the cleaned dataset using the Qwen chat template and split it.
"""

import os
import json
from datasets import load_from_disk, DatasetDict
from transformers import AutoTokenizer
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "data")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")

# System prompt to prime the bot for customer service
SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."

def format_and_split():
    print("Loading cleaned dataset...")
    ds = load_from_disk(os.path.join(DATA_DIR, "processed"))
    
    # Initialize tokenizer to get the chat template
    print(f"Loading tokenizer for {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def format_row(example):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["instruction"]},
            {"role": "assistant", "content": example["response"]}
        ]
        # Apply chat template
        text = tokenizer.apply_chat_template(messages, tokenize=False)
        return {"text": text}

    print("Applying Qwen chat template...")
    ds_formatted = ds.map(format_row)

    # 80/10/10 Split
    print("Splitting dataset 80/10/10...")
    # First split: 80% train, 20% temp (val + test)
    train_test = ds_formatted.train_test_split(test_size=0.2, seed=42)
    # Second split: 50% of the 20% for val, 50% for test (so 10% and 10% of total)
    val_test = train_test["test"].train_test_split(test_size=0.5, seed=42)

    final_ds = DatasetDict({
        "train": train_test["train"],
        "validation": val_test["train"],
        "test": val_test["test"]
    })

    print(f"Train size: {len(final_ds['train'])}")
    print(f"Validation size: {len(final_ds['validation'])}")
    print(f"Test size: {len(final_ds['test'])}")

    # Save to JSONL for SFTTrainer (Vast.ai)
    out_dir = os.path.join(DATA_DIR, "processed")
    for split_name, split_data in final_ds.items():
        out_path = os.path.join(out_dir, f"{split_name}.jsonl")
        split_data.to_json(out_path, orient="records", lines=True)
        print(f"Saved {split_name} to {out_path}")

    print("\nPreview of formatted text:")
    print(final_ds["train"][0]["text"])

if __name__ == "__main__":
    format_and_split()