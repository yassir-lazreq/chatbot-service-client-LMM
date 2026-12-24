"""End-to-end CPU-only data preparation for the chatbot.

Pipeline: load raw Bitext → clean → format as Qwen ChatML → stratified split.

Run locally once (no GPU required), then upload `data/processed/*.jsonl` to the
remote GPU instance:

    python -m src.data.prepare
    scp -r data/processed user@<vast-ip>:/app/data/

Outputs:
    data/processed/train.jsonl       (80%)
    data/processed/validation.jsonl  (10%)
    data/processed/test.jsonl        (10%)
"""

import argparse

from src.data.clean import clean_examples, validate_schema
from src.data.format import DEFAULT_SYSTEM_PROMPT, format_dataframe
from src.data.load import load_bitext_dataset
from src.data.split import DEFAULT_SEED, SPLIT_RATIOS, split_and_write


def prepare_data(
    output_dir: str = "data/processed",
    seed: int = DEFAULT_SEED,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    tokenizer=None,
    ratios=SPLIT_RATIOS,
):
    """Load, clean, format and split the dataset; returns written file paths."""
    df = load_bitext_dataset("train")
    print(f"[prepare] Raw rows: {len(df)}")

    df = clean_examples(df)
    if not validate_schema(df):
        raise ValueError("Cleaned dataset failed schema validation.")
    print(f"[prepare] Clean rows: {len(df)}")

    df = format_dataframe(df, tokenizer=tokenizer, system_prompt=system_prompt)
    print(f"[prepare] Formatted rows: {len(df)} (columns: {list(df.columns)})")

    paths = split_and_write(
        df,
        output_dir=output_dir,
        ratios=ratios,
        seed=seed,
        intent_col="intent",
    )
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare processed JSONL splits (CPU-only)")
    parser.add_argument("--output-dir", type=str, default="data/processed")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional tokenizer model name to render the chat template",
    )
    args = parser.parse_args()

    tok = None
    if args.model_name:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    paths = prepare_data(
        output_dir=args.output_dir,
        seed=args.seed,
        system_prompt=args.system_prompt,
        tokenizer=tok,
    )
    print("\n✅ Data preparation complete:")
    for split_name, path in paths.items():
        print(f"   {split_name:10s} → {path}")
