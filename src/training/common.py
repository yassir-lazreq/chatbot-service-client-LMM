"""Shared utilities for remote-only LoRA / QLoRA training.

Training is intentionally remote-only: `require_cuda()` refuses to run on a
machine without a CUDA GPU. Use scripts/train_remote.sh on a Vast.ai instance.
"""

import inspect
import os
import random

import torch
from datasets import load_dataset
from peft import LoraConfig
from transformers import (
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."

LORA_R = int(os.getenv("RANK", "16"))
LORA_ALPHA = int(os.getenv("ALPHA", "32"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0.05"))
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


def log(prefix: str, msg: str):
    print(f"[{prefix}] {msg}")


def require_cuda(prefix: str):
    """Abort unless a CUDA GPU is available (training is remote-only)."""
    if not torch.cuda.is_available():
        raise SystemExit(
            f"[{prefix}] No CUDA GPU detected. Training is remote-only — run on the "
            "Vast.ai GPU instance (see scripts/setup_vast.sh and scripts/train_remote.sh)."
        )
    log(prefix, f"GPU: {torch.cuda.get_device_name(0)}")


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_bf16_supported() -> bool:
    return bool(torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)())


def preferred_dtype() -> torch.dtype:
    if is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def load_tokenizer(model_name: str = DEFAULT_MODEL_NAME):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_lora_config(r=None, alpha=None, dropout=None, target_modules=None) -> LoraConfig:
    """Return the project's LoRA configuration (r=16, alpha=32, dropout=0.05)."""
    return LoraConfig(
        r=int(r if r is not None else LORA_R),
        lora_alpha=int(alpha if alpha is not None else LORA_ALPHA),
        target_modules=list(target_modules or TARGET_MODULES),
        lora_dropout=float(dropout if dropout is not None else LORA_DROPOUT),
        bias="none",
        task_type="CAUSAL_LM",
    )


def load_chat_dataset(
    path: str,
    tokenizer,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_seq_length: int = 512,
    split: str = "train",
):
    """Load a processed JSONL split and tokenize its `text` column."""
    ds = load_dataset("json", data_files=path, split=split)

    if "text" not in ds.column_names:
        if "instruction" not in ds.column_names or "response" not in ds.column_names:
            raise ValueError(
                f"{path}: expected 'text' or 'instruction'+'response' columns, got {ds.column_names}"
            )

        def _format(example):
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": example["instruction"]})
            messages.append({"role": "assistant", "content": example["response"]})
            return {"text": tokenizer.apply_chat_template(messages, tokenize=False)}

        ds = ds.map(_format, load_from_cache_file=False, desc="Formatting chat template")

    ds = ds.select_columns(["text"])

    def _tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_seq_length)

    ds = ds.map(
        _tokenize,
        batched=True,
        remove_columns=["text"],
        load_from_cache_file=False,
        desc="Tokenizing",
    )
    return ds


def build_training_args(
    output_dir: str,
    *,
    epochs: int = 10,
    max_steps: int = -1,
    batch_size: int = 4,
    grad_accum: int = 4,
    learning_rate: float = 2e-4,
    eval_steps: int = 200,
    seed: int = 42,
    optim: str = None,
    use_eval: bool = True,
):
    """Build TrainingArguments across transformers versions."""
    bf16 = is_bf16_supported()
    fp16 = torch.cuda.is_available() and not bf16

    kwargs = dict(
        output_dir=output_dir,
        num_train_epochs=epochs,
        max_steps=max_steps if max_steps and max_steps > 0 else -1,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=0.01,
        logging_steps=10,
        save_steps=eval_steps,
        save_total_limit=2,
        report_to="none",
        seed=seed,
        data_seed=seed,
        gradient_checkpointing=True,
        bf16=bf16,
        fp16=fp16,
        remove_unused_columns=False,
        lr_scheduler_type="cosine",
    )
    if optim:
        kwargs["optim"] = optim

    if use_eval:
        kwargs["eval_steps"] = eval_steps
        kwargs["save_strategy"] = "steps"
        kwargs["load_best_model_at_end"] = True
        kwargs["metric_for_best_model"] = "eval_loss"
        kwargs["greater_is_better"] = False
    else:
        kwargs["save_strategy"] = "epoch"
        kwargs["load_best_model_at_end"] = False

    # transformers renamed evaluation_strategy -> eval_strategy in 4.46
    params = inspect.signature(TrainingArguments.__init__).parameters
    eval_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[eval_key] = "steps" if use_eval else "no"

    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs = {k: v for k, v in kwargs.items() if k in params}

    return TrainingArguments(**kwargs)


def build_trainer(model, tokenizer, train_ds, eval_ds, args, use_eval: bool, patience: int = 2) -> Trainer:
    """Create a transformers Trainer with a causal-LM data collator."""
    collator_params = inspect.signature(DataCollatorForLanguageModeling.__init__).parameters
    if "tokenizer" in collator_params:
        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    else:
        collator = DataCollatorForLanguageModeling(processing_class=tokenizer, mlm=False)

    callbacks = []
    if use_eval and patience and patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=patience))

    return Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if use_eval else None,
        data_collator=collator,
        callbacks=callbacks,
    )
