"""Train and save a LoRA adapter (remote GPU only).

Training is intentionally remote-only: the script refuses to run without a
CUDA GPU. Run it on a Vast.ai (or any Linux GPU) instance:

    bash scripts/train_remote.sh lora

Or directly inside the conda env 'lmm-chatbot':
    python -m src.training.train_lora \
        --train-data data/processed/train.jsonl \
        --val-data data/processed/validation.jsonl \
        --output-dir adapters/lora \
        --model-name Qwen/Qwen2.5-1.5B-Instruct
"""

import argparse
import os

from peft import get_peft_model
from transformers import AutoModelForCausalLM

from src.training.common import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SYSTEM_PROMPT,
    build_lora_config,
    build_trainer,
    build_training_args,
    load_chat_dataset,
    load_tokenizer,
    log,
    preferred_dtype,
    require_cuda,
    set_seed,
)


def train_lora(
    train_data_path: str = "data/processed/train.jsonl",
    val_data_path: str = "data/processed/validation.jsonl",
    output_dir: str = "adapters/lora",
    model_name: str = DEFAULT_MODEL_NAME,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    epochs: int = 10,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    max_steps: int = -1,
    max_seq_length: int = 512,
    eval_steps: int = 200,
    patience: int = 2,
    seed: int = 42,
    r=None,
    alpha=None,
    lora_dropout=None,
):
    """Fine-tune a LoRA adapter on the processed Bitext splits (GPU only)."""
    prefix = "train_lora"
    require_cuda(prefix)
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)

    log(prefix, f"Loading base model: {model_name}")
    tokenizer = load_tokenizer(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=preferred_dtype(),
        device_map="auto",
        trust_remote_code=True,
    )

    log(prefix, "Applying LoRA configuration...")
    lora_config = build_lora_config(r=r, alpha=alpha, dropout=lora_dropout)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.config.use_cache = False
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    log(prefix, f"Loading training data: {train_data_path}")
    train_ds = load_chat_dataset(train_data_path, tokenizer, system_prompt, max_seq_length)
    use_eval = bool(val_data_path and os.path.exists(val_data_path))
    eval_ds = (
        load_chat_dataset(val_data_path, tokenizer, system_prompt, max_seq_length)
        if use_eval
        else None
    )

    args = build_training_args(
        output_dir,
        epochs=epochs,
        max_steps=max_steps,
        batch_size=batch_size,
        grad_accum=grad_accum,
        learning_rate=learning_rate,
        eval_steps=eval_steps,
        seed=seed,
        use_eval=use_eval,
    )
    trainer = build_trainer(model, tokenizer, train_ds, eval_ds, args, use_eval, patience)

    log(prefix, "Starting training...")
    trainer.train()

    log(prefix, f"Saving LoRA adapter to: {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    log(prefix, "LoRA training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LoRA adapter on Bitext data (remote GPU)")
    parser.add_argument("--train-data", type=str, default="data/processed/train.jsonl")
    parser.add_argument("--val-data", type=str, default="data/processed/validation.jsonl")
    parser.add_argument("--output-dir", type=str, default="adapters/lora")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--r", type=int, default=None, help="LoRA rank (default: env RANK or 16)")
    parser.add_argument("--alpha", type=int, default=None, help="LoRA alpha (default: env ALPHA or 32)")
    parser.add_argument("--lora-dropout", type=float, default=None)
    args = parser.parse_args()

    train_lora(
        train_data_path=args.train_data,
        val_data_path=args.val_data,
        output_dir=args.output_dir,
        model_name=args.model_name,
        system_prompt=args.system_prompt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        max_seq_length=args.max_seq_length,
        eval_steps=args.eval_steps,
        patience=args.patience,
        seed=args.seed,
        r=args.r,
        alpha=args.alpha,
        lora_dropout=args.lora_dropout,
    )
