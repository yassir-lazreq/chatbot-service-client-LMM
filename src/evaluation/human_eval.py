"""Prepare a sample of model outputs for manual human scoring.

Reads the three model output JSON files (baseline, LoRA, QLoRA) and selects
a reproducible 20-sample subset, writing a CSV that a human evaluator scores
for relevance, coherence, and fluency on a 1–5 scale.

Output CSV columns:
    sample_id, prompt, reference,
    baseline_output, lora_output, qlora_output,
    baseline_relevance, baseline_coherence, baseline_fluency,
    lora_relevance, lora_coherence, lora_fluency,
    qlora_relevance, qlora_coherence, qlora_fluency,
    notes
"""

import argparse
import csv
import json
import os
import random
from typing import Dict, List


DEFAULT_SAMPLE_SIZE = 20
DEFAULT_SEED = 42

FIELDNAMES = [
    "sample_id",
    "prompt",
    "reference",
    "baseline_output",
    "lora_output",
    "qlora_output",
    "baseline_relevance",
    "baseline_coherence",
    "baseline_fluency",
    "lora_relevance",
    "lora_coherence",
    "lora_fluency",
    "qlora_relevance",
    "qlora_coherence",
    "qlora_fluency",
    "notes",
]


def _load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_test_references(test_data_path: str) -> List[str]:
    if not test_data_path or not os.path.exists(test_data_path):
        return []
    refs = []
    with open(test_data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                refs.append(str(rec.get("response", "")))
    return refs


def _sample_indices(n: int, sample_size: int = DEFAULT_SAMPLE_SIZE, seed: int = DEFAULT_SEED) -> List[int]:
    """Return a deterministic sample of indices from 0..n-1."""
    rng = random.Random(seed)
    indices = list(range(n))
    rng.shuffle(indices)
    return sorted(indices[: min(sample_size, n)])


def sample_for_review(
    baseline_path: str,
    lora_path: str,
    qlora_path: str,
    output_path: str,
    sample_size: int = DEFAULT_SAMPLE_SIZE,
    seed: int = DEFAULT_SEED,
    test_data_path: str = "data/processed/test.jsonl",
):
    """Select 20 reproducible samples and write a human-evaluation CSV."""
    baseline = _load_json(baseline_path)
    lora = _load_json(lora_path)
    qlora = _load_json(qlora_path)

    n = min(len(baseline), len(lora), len(qlora))
    if n == 0:
        raise ValueError("Model output files are empty.")

    test_refs = _load_test_references(test_data_path)
    indices = _sample_indices(n, sample_size=sample_size, seed=seed)

    rows = []
    for idx in indices:
        b, l, q = baseline[idx], lora[idx], qlora[idx]
        prompt = b.get("prompt") or b.get("instruction") or ""
        reference = b.get("reference") or b.get("ground_truth") or ""
        if not str(reference).strip() and idx < len(test_refs):
            reference = test_refs[idx]

        rows.append(
            {
                "sample_id": idx + 1,
                "prompt": prompt,
                "reference": reference,
                "baseline_output": b.get("response", ""),
                "lora_output": l.get("response", ""),
                "qlora_output": q.get("response", ""),
                "baseline_relevance": "",
                "baseline_coherence": "",
                "baseline_fluency": "",
                "lora_relevance": "",
                "lora_coherence": "",
                "lora_fluency": "",
                "qlora_relevance": "",
                "qlora_coherence": "",
                "qlora_fluency": "",
                "notes": "",
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Human-eval CSV written to {output_path}")
    print(f"   {len(rows)} samples (out of {n} total) — seed={seed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sample 20 examples for human evaluation")
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline outputs JSON")
    parser.add_argument("--lora", type=str, required=True, help="Path to LoRA outputs JSON")
    parser.add_argument("--qlora", type=str, required=True, help="Path to QLoRA outputs JSON")
    parser.add_argument("--output", type=str, default="results/human_eval.csv", help="Output CSV path")
    parser.add_argument("--size", type=int, default=DEFAULT_SAMPLE_SIZE, help="Number of samples")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed")
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/processed/test.jsonl",
        help="Test JSONL used as reference fallback",
    )
    args = parser.parse_args()

    sample_for_review(
        baseline_path=args.baseline,
        lora_path=args.lora,
        qlora_path=args.qlora,
        output_path=args.output,
        sample_size=args.size,
        seed=args.seed,
        test_data_path=args.test_data,
    )
