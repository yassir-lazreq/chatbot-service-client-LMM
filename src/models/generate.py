"""Inference helper for base and adapter-backed models.

Supports three modes:
  - baseline : Qwen2.5-1.5B-Instruct with no adapters
  - lora     : LoRA adapter loaded from adapters/lora/
  - qlora    : QLoRA adapter loaded from adapters/qlora/ (4-bit base model)

Designed to run on the remote GPU instance (e.g. Vast.ai) as part of
scripts/eval_all.sh. QLoRA mode requires CUDA (bitsandbytes 4-bit).

Usage:
    python -m src.models.generate --model baseline --data data/processed/test.jsonl --output data/eval/baseline_outputs.json
    python -m src.models.generate --model lora --adapter adapters/lora --data data/processed/test.jsonl --output data/eval/lora_outputs.json
    python -m src.models.generate --model qlora --adapter adapters/qlora --data data/processed/test.jsonl --output data/eval/qlora_outputs.json
"""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."


# ──────────────────────────────────────────────────────────────────────
# Tokenizer & model loading
# ──────────────────────────────────────────────────────────────────────


def _cuda_available() -> bool:
    return torch.cuda.is_available()


def _preferred_dtype() -> torch.dtype:
    if not _cuda_available():
        return torch.float32
    if getattr(torch.cuda, "is_bf16_supported", lambda: False)():
        return torch.bfloat16
    return torch.float16


def _load_tokenizer(model_name: str = DEFAULT_MODEL_NAME) -> AutoTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_base_model(model_name: str = DEFAULT_MODEL_NAME):
    kwargs = {
        "torch_dtype": _preferred_dtype(),
        "trust_remote_code": True,
    }
    if _cuda_available():
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not _cuda_available():
        model.to("cpu")
    model.eval()
    return model


def _load_lora_adapter(model: torch.nn.Module, adapter_path: str = "adapters/lora"):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


def _load_qlora_adapter(model_name: str, adapter_path: str = "adapters/qlora"):
    """Load the base model in 4-bit NF4 and attach the QLoRA adapter."""
    if not _cuda_available():
        raise RuntimeError(
            "QLoRA inference requires a CUDA GPU (bitsandbytes 4-bit). "
            "Run this on the remote GPU instance."
        )
    from peft import PeftModel
    from transformers import BitsAndBytesConfig

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=_preferred_dtype(),
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model


# ──────────────────────────────────────────────────────────────────────
# Prompt formatting (Qwen chat template)
# ──────────────────────────────────────────────────────────────────────


def _apply_chat_template(
    tokenizer,
    instruction: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    """Format a prompt using the Qwen chat template with a generation prompt."""
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": instruction})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ──────────────────────────────────────────────────────────────────────
# Response generation
# ──────────────────────────────────────────────────────────────────────


def _generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    do_sample: bool = False,
    **kwargs,
) -> str:
    """Generate a response for a single prompt."""
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "use_cache": True,
    }
    if do_sample:
        gen_kwargs.update(
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            top_k=50,
        )
    else:
        gen_kwargs.update(do_sample=False)
    gen_kwargs.update(kwargs)

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated_ids = outputs[:, inputs.input_ids.shape[1] :]
    response = tokenizer.decode(generated_ids[0], skip_special_tokens=True).strip()
    return response


# ──────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────


def generate_response(
    model_mode: str = "baseline",
    adapter_path: str = None,
    data_path: str = None,
    output_path: str = None,
    model_name: str = DEFAULT_MODEL_NAME,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    limit: int = 0,
    seed: int = 42,
    **generation_kwargs,
):
    """Run inference on test data and write predictions to JSON.

    Args:
        model_mode: "baseline", "lora", or "qlora"
        adapter_path: Path to LoRA/QLoRA adapter (required for lora/qlora)
        data_path: Path to JSONL with instruction/response (or prompt) fields
        output_path: Path to write the output JSON array
        model_name: Base model identifier
        system_prompt: System prompt used during training
        limit: If > 0, evaluate only the first N records
        seed: Random seed (for sampling mode)
        **generation_kwargs: Passed to _generate() (max_new_tokens, temperature, do_sample)
    """
    torch.manual_seed(seed)
    tokenizer = _load_tokenizer(model_name)

    if model_mode == "baseline":
        model = _load_base_model(model_name)
    elif model_mode == "lora":
        if not adapter_path:
            raise ValueError("adapter_path is required for LoRA mode")
        model = _load_lora_adapter(_load_base_model(model_name), adapter_path)
    elif model_mode == "qlora":
        if not adapter_path:
            raise ValueError("adapter_path is required for QLoRA mode")
        model = _load_qlora_adapter(model_name, adapter_path)
    else:
        raise ValueError(f"Unknown model mode: {model_mode}")

    # Load evaluation records
    records = []
    if data_path and os.path.exists(data_path):
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    records.append({"instruction": line, "response": ""})
    else:
        prompt = generation_kwargs.pop("prompt", None)
        if prompt:
            resp = _generate(model, tokenizer, prompt, **generation_kwargs)
            result = {"prompt": prompt, "response": resp, "mode": model_mode}
            if output_path:
                os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump([result], f, ensure_ascii=False, indent=2)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        raise ValueError("Either an existing data_path or prompt must be provided")

    if limit and limit > 0:
        records = records[:limit]

    results = []
    for i, rec in enumerate(records):
        instruction = rec.get("instruction") or rec.get("prompt") or ""
        if not instruction:
            continue
        reference = rec.get("reference") or rec.get("ground_truth") or rec.get("response", "")

        prompt = _apply_chat_template(tokenizer, instruction, system_prompt=system_prompt)
        response = _generate(model, tokenizer, prompt, **generation_kwargs)

        results.append(
            {
                "instruction": instruction,
                "prompt": instruction,
                "response": response,
                "reference": reference,
                "mode": model_mode,
                "category": rec.get("category"),
                "intent": rec.get("intent"),
            }
        )
        if (i + 1) % 10 == 0 or (i + 1) == len(records):
            print(f"[generate] {model_mode}: {i + 1}/{len(records)}")

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"✅ {model_mode.upper()} generation complete: {len(results)} predictions → {output_path}")

    return results


# ──────────────────────────────────────────────────────────────────────
# CLI: python -m src.models.generate
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate chatbot responses (baseline / LoRA / QLoRA)")
    parser.add_argument("--model", choices=["baseline", "lora", "qlora"], required=True)
    parser.add_argument("--adapter", type=str, default=None, help="Path to LoRA/QLoRA adapter directory")
    parser.add_argument("--data", type=str, default="data/processed/test.jsonl", help="Test JSONL path")
    parser.add_argument("--output", type=str, default=None, help="Output JSON path")
    parser.add_argument("--model-name", type=str, default=DEFAULT_MODEL_NAME, help="Base model name")
    parser.add_argument("--system-prompt", type=str, default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--max-tokens", type=int, default=256, help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--do-sample", action="store_true", help="Sample instead of greedy decoding")
    parser.add_argument("--limit", type=int, default=0, help="Evaluate only first N records (0 = all)")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    output_path = args.output or f"data/eval/{args.model}_outputs.json"

    generate_response(
        model_mode=args.model,
        adapter_path=args.adapter,
        data_path=args.data,
        output_path=output_path,
        model_name=args.model_name,
        system_prompt=args.system_prompt,
        limit=args.limit,
        seed=args.seed,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        do_sample=args.do_sample,
    )
