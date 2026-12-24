"""Compute text-generation evaluation metrics: BLEU, ROUGE, and BERTScore.

Reads the three model output JSON arrays produced by src.models.generate and
writes one CSV row per model to results/metrics.csv.

Expected JSON format (from src.models.generate):
    [
        {
            "instruction": "string",
            "prompt": "string",
            "response": "string (model prediction)",
            "reference": "string (ground truth)",
            "mode": "baseline|lora|qlora",
            "category": "string (optional)",
            "intent": "string (optional)",
        },
        ...
    ]

If the legacy format is missing "reference", references are taken from the
test JSONL file (data/processed/test.jsonl) by position.
"""

import argparse
import csv
import json
import os
from typing import Dict, List


# ────────────────────────────────────────────────────────────────────
# Lazy metric loading (keeps --help / imports lightweight)
# ────────────────────────────────────────────────────────────────────
_METRIC_CACHE: Dict[str, object] = {}


def _get_metric(name: str):
    if name not in _METRIC_CACHE:
        import evaluate

        _METRIC_CACHE[name] = evaluate.load(name)
    return _METRIC_CACHE[name]


# ────────────────────────────────────────────────────────────────────
# Metric computation
# ────────────────────────────────────────────────────────────────────


def _compute_bleu(references: List[str], predictions: List[str]) -> float:
    """Corpus BLEU on the 0-100 scale (sacrebleu)."""
    import sacrebleu

    return float(sacrebleu.corpus_bleu(predictions, [references]).score)


def _compute_rouge(references: List[str], predictions: List[str]) -> Dict[str, float]:
    """ROUGE-1/2/L summary scores (0-1)."""
    result = _get_metric("rouge").compute(predictions=predictions, references=references)
    return {
        "rouge1": float(result["rouge1"]),
        "rouge2": float(result["rouge2"]),
        "rougeL": float(result["rougeL"]),
    }


def _compute_bertscore(references: List[str], predictions: List[str]) -> Dict[str, float]:
    """BERTScore precision/recall/F1 (averaged)."""
    result = _get_metric("bert_score").compute(
        predictions=predictions, references=references, lang="en"
    )
    return {
        "bertscore_precision": float(sum(result["precision"]) / len(result["precision"])),
        "bertscore_recall": float(sum(result["recall"]) / len(result["recall"])),
        "bertscore_f1": float(sum(result["f1"]) / len(result["f1"])),
    }


def _load_json(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_references(records: List[Dict], test_data_path: str, n: int) -> List[str]:
    """Get ground-truth references from predictions, falling back to test JSONL."""
    refs = [
        str(r.get("reference") or r.get("ground_truth") or "")
        for r in records[:n]
    ]
    if all(ref.strip() for ref in refs):
        return refs

    if not test_data_path or not os.path.exists(test_data_path):
        raise ValueError(
            "Predictions have no 'reference' field and test data file was not found: "
            f"{test_data_path}. Re-run generation with src.models.generate or pass --test-data."
        )

    test_records = []
    with open(test_data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                test_records.append(json.loads(line))
    if len(test_records) < n:
        raise ValueError(
            f"Test data has {len(test_records)} rows but predictions have {n}."
        )
    return [
        ref if ref.strip() else str(test_records[i].get("response", ""))
        for i, ref in enumerate(refs)
    ]


# ────────────────────────────────────────────────────────────────────
# Public API / CLI
# ────────────────────────────────────────────────────────────────────


def compute_metrics(
    baseline_path: str,
    lora_path: str,
    qlora_path: str,
    output_path: str,
    test_data_path: str = "data/processed/test.jsonl",
):
    """Compute BLEU/ROUGE/BERTScore for three model outputs and write a CSV."""
    baseline_records = _load_json(baseline_path)
    lora_records = _load_json(lora_path)
    qlora_records = _load_json(qlora_path)

    n = min(len(baseline_records), len(lora_records), len(qlora_records))
    if n == 0:
        raise ValueError("Model output files are empty.")

    references = _resolve_references(baseline_records, test_data_path, n)
    model_preds = {
        "baseline": [str(r.get("response", "")) for r in baseline_records[:n]],
        "lora": [str(r.get("response", "")) for r in lora_records[:n]],
        "qlora": [str(r.get("response", "")) for r in qlora_records[:n]],
    }

    rows = []
    for model_name, preds in model_preds.items():
        bleu = _compute_bleu(references, preds)
        rouge = _compute_rouge(references, preds)
        bert = _compute_bertscore(references, preds)
        rows.append(
            {
                "model": model_name,
                "bleu": bleu,
                "rouge1": rouge["rouge1"],
                "rouge2": rouge["rouge2"],
                "rougeL": rouge["rougeL"],
                "bertscore_precision": bert["bertscore_precision"],
                "bertscore_recall": bert["bertscore_recall"],
                "bertscore_f1": bert["bertscore_f1"],
            }
        )

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fieldnames = [
        "model",
        "bleu",
        "rouge1",
        "rouge2",
        "rougeL",
        "bertscore_precision",
        "bertscore_recall",
        "bertscore_f1",
    ]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"✅ Metrics written to {output_path} ({n} samples)")
    for row in rows:
        print(
            f"   {row['model']:8s}: BLEU={row['bleu']:.2f} | "
            f"ROUGE-L={row['rougeL']:.3f} | BERTScore-F1={row['bertscore_f1']:.3f}"
        )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute BLEU/ROUGE/BERTScore for model outputs")
    parser.add_argument("--baseline", type=str, required=True, help="Path to baseline outputs JSON")
    parser.add_argument("--lora", type=str, required=True, help="Path to LoRA outputs JSON")
    parser.add_argument("--qlora", type=str, required=True, help="Path to QLoRA outputs JSON")
    parser.add_argument("--output", type=str, default="results/metrics.csv", help="Metrics CSV path")
    parser.add_argument(
        "--test-data",
        type=str,
        default="data/processed/test.jsonl",
        help="Test JSONL used as reference fallback",
    )
    args = parser.parse_args()

    compute_metrics(
        args.baseline,
        args.lora,
        args.qlora,
        args.output,
        test_data_path=args.test_data,
    )
