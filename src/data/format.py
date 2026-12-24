"""Format examples as Qwen chat conversations.

Maps dataset fields to the Qwen chat template format:
    [
        {"role": "system", "content": "<system_prompt>"},
        {"role": "user", "content": "<user_instruction>"},
        {"role": "assistant", "content": "<assistant_response>"},
    ]

Critical design decisions:
  - `{{Entity}}` placeholders are preserved verbatim — the model must learn
    to generate entity values (e.g., {{Order Number}}, {{Account Type}}).
  - No automatic entity normalization; the raw text is passed through.
  - Optional system prompt injection (e.g., "You are a customer support agent").
"""

import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd


DEFAULT_SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."


# ────────────────────────────────────────────────────────────────────
# Chat template formatting
# ──────────────────────────────────────────────────────────────────


def format_example(
    example: Dict[str, Any],
    tokenizer=None,
    system_prompt: Optional[str] = "",
    return_chat: bool = True,
) -> Dict[str, Any]:
    """Format one example into Qwen chat template structure.

    Args:
        example: Dict with at least "instruction" and "response" keys.
        tokenizer: Optional AutoTokenizer — if provided, the chat template
            will be applied via tokenizer.apply_chat_template().
        system_prompt: Optional prepended system message (e.g.,
            "You are a helpful customer support agent.").
        return_chat: If True (default), returns a list of message dicts.
            If False, returns a single concatenated prompt string.

    Returns:
        If return_chat=True: {"chat": [{"role": "system", ...}, ...]}
        If return_chat=False: {"prompt": "<formatted prompt string>"}
    """
    instruction = example.get("instruction", "")
    response = example.get("response", "")

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})
    messages.append({"role": "assistant", "content": response})

    if return_chat:
        return {"chat": messages}
    else:
        if tokenizer is not None:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False)
        else:
            prompt = render_chat_template(example, tokenizer=None, system_prompt=system_prompt or "")
        return {"prompt": prompt}


def render_chat_template(
    example: Dict[str, Any],
    tokenizer=None,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Render one example to the Qwen ChatML string used for training.

    Uses the tokenizer's chat template when a tokenizer is supplied; otherwise
    falls back to the deterministic Qwen2.5 ChatML format (no model download
    needed for CPU-only data preparation).
    """
    instruction = str(example.get("instruction", ""))
    response = str(example.get("response", ""))

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})
    messages.append({"role": "assistant", "content": response})

    if tokenizer is not None:
        return tokenizer.apply_chat_template(messages, tokenize=False)

    parts = []
    if system_prompt:
        parts.append(f"<|im_start|>system\n{system_prompt}<|im_end|>\n")
    parts.append(
        f"<|im_start|>user\n{instruction}<|im_end|>\n"
        f"<|im_start|>assistant\n{response}<|im_end|>"
    )
    return "".join(parts)


# ────────────────────────────────────────────────────────────────────
# Batch formatting
# ────────────────────────────────────────────────────────────────────


def format_batch(
    examples: List[Dict[str, Any]],
    tokenizer=None,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
    save_path: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Format a batch of examples.

    Args:
        examples: List of dicts, each with "instruction" and "response".
        tokenizer: Optional tokenizer for chat template application.
        system_prompt: Optional system message prepended to every example.
        save_path: If provided, the formatted chats are also saved as JSONL.

    Returns:
        List of {"chat": [...]} dicts.
    """
    results = []
    for ex in examples:
        result = format_example(
            ex,
            tokenizer=tokenizer,
            system_prompt=system_prompt or "",
            return_chat=True,
        )
        results.append(result)

    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    return results


# ────────────────────────────────────────────────────────────────────
# Dataset-level formatting (apply to a pandas DataFrame)
# ────────────────────────────────────────────────────────────────────


def format_dataframe(
    df: pd.DataFrame,
    tokenizer=None,
    system_prompt: Optional[str] = DEFAULT_SYSTEM_PROMPT,
) -> pd.DataFrame:
    """Add the training `text` column (Qwen ChatML) to a DataFrame.

    Matches the schema of data/processed/*.jsonl:
        instruction, category, intent, response, text

    Args:
        df: DataFrame with at least "instruction" and "response" columns.
        tokenizer: Optional tokenizer for chat template application.
        system_prompt: System prompt prepended to every example.

    Returns:
        DataFrame with a new "text" column.
    """
    df = df.copy()
    texts = []
    for _, row in df.iterrows():
        ex = {"instruction": row["instruction"], "response": row["response"]}
        texts.append(render_chat_template(ex, tokenizer=tokenizer, system_prompt=system_prompt))
    df["text"] = texts
    return df


# ────────────────────────────────────────────────────────────────────
# CLI when run directly
# ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Format examples as Qwen chat conversations")
    parser.add_argument("--input", type=str, default=None, help="Path to input CSV or JSONL")
    parser.add_argument("--output", type=str, default=None, help="Path to write formatted JSONL")
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT, help="System prompt")
    parser.add_argument("--model-name", type=str, default=None, help="Optional tokenizer model name")

    args = parser.parse_args()

    tokenizer = None
    if args.model_name:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)

    # Load input
    if args.input and os.path.exists(args.input):
        if args.input.endswith(".jsonl"):
            with open(args.input, "r", encoding="utf-8") as f:
                data = [json.loads(line) for line in f if line.strip()]
        elif args.input.endswith(".json"):
            with open(args.input, "r", encoding="utf-8") as f:
                obj = json.load(f)
            data = obj if isinstance(obj, list) else [obj]
        else:
            df_in = pd.read_csv(args.input)
            data = df_in.to_dict(orient="records")
    else:
        from src.data.load import load_bitext_dataset

        data = load_bitext_dataset("train").to_dict(orient="records")
        print(f"Loaded {len(data)} examples from HF.")

    # Format each record, keeping metadata columns
    formatted = []
    for ex in data:
        rec = dict(ex)
        rec["text"] = render_chat_template(rec, tokenizer=tokenizer, system_prompt=args.system_prompt)
        formatted.append(rec)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as f:
            for rec in formatted:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"✅ Formatted {len(formatted)} examples → {args.output}")
    else:
        print(f"✅ Formatted {len(formatted)} examples.")
        print(json.dumps(formatted[0], ensure_ascii=False, indent=2)[:500] + "...")
