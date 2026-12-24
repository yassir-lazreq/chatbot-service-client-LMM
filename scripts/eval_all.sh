#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Evaluation Pipeline for LMM Chatbot Service (remote GPU instance)
# Generates baseline + LoRA + QLoRA predictions, computes BLEU/ROUGE/BERTScore,
# and builds the 20-sample human-evaluation sheet.
#
# Run on the Vast.ai GPU instance (no local training/eval):
#   bash scripts/eval_all.sh
#
# Environment overrides (or set in .env):
#   EVAL_LIMIT=100      # number of test samples (0 = full test split)
#   EVAL_MAX_TOKENS=256
#   MODEL_NAME=Qwen/Qwen2.5-1.5B-Instruct
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

# Load environment vars (HF_TOKEN is optional for public models/datasets)
if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

: "${MODEL_NAME:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${EVAL_LIMIT:=100}"
: "${EVAL_MAX_TOKENS:=256}"
: "${SYSTEM_PROMPT:=You are a helpful and professional customer support assistant.}"
PYTHON_BIN="${PYTHON_BIN:-python}"

log() { echo "[eval] $1"; }

# --- Step 0: GPU + artifact checks ---
log "Checking CUDA GPU..."
if ! "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "❌ No CUDA GPU detected. Run evaluation on a GPU instance (e.g. Vast.ai)." >&2
    exit 1
fi

log "Checking processed data splits..."
for split in train.jsonl validation.jsonl test.jsonl; do
    if [ ! -f "data/processed/$split" ]; then
        echo "❌ Missing data/processed/$split" >&2
        echo "   Run data preparation locally (python -m src.data.prepare) and upload data/processed/." >&2
        exit 1
    fi
done

for adapter in lora qlora; do
    if [ ! -f "adapters/$adapter/adapter_config.json" ]; then
        echo "❌ Missing adapters/$adapter/adapter_config.json" >&2
        echo "   Copy the trained adapter from the GPU instance (scp -r user@host:/app/adapters/$adapter adapters/)." >&2
        exit 1
    fi
done

mkdir -p data/eval results

GEN_ARGS=(
    --data "data/processed/test.jsonl"
    --model-name "$MODEL_NAME"
    --system-prompt "$SYSTEM_PROMPT"
    --max-tokens "$EVAL_MAX_TOKENS"
    --limit "$EVAL_LIMIT"
)

# --- Step 1: Generate outputs for each model configuration ---
log "▶️  Generating baseline outputs (limit=${EVAL_LIMIT})..."
"$PYTHON_BIN" -m src.models.generate --model baseline \
    "${GEN_ARGS[@]}" --output "data/eval/baseline_outputs.json"

log "▶️  Generating LoRA outputs..."
"$PYTHON_BIN" -m src.models.generate --model lora --adapter "adapters/lora" \
    "${GEN_ARGS[@]}" --output "data/eval/lora_outputs.json"

log "▶️  Generating QLoRA outputs..."
"$PYTHON_BIN" -m src.models.generate --model qlora --adapter "adapters/qlora" \
    "${GEN_ARGS[@]}" --output "data/eval/qlora_outputs.json"

# --- Step 2: Compute metrics ---
log "📊 Computing BLEU/ROUGE/BERTScore metrics..."
"$PYTHON_BIN" -m src.evaluation.metrics \
    --baseline "data/eval/baseline_outputs.json" \
    --lora "data/eval/lora_outputs.json" \
    --qlora "data/eval/qlora_outputs.json" \
    --test-data "data/processed/test.jsonl" \
    --output "results/metrics.csv"

# --- Step 3: Human evaluation sampling ---
log "👥 Sampling 20 examples for human evaluation..."
"$PYTHON_BIN" -m src.evaluation.human_eval \
    --baseline "data/eval/baseline_outputs.json" \
    --lora "data/eval/lora_outputs.json" \
    --qlora "data/eval/qlora_outputs.json" \
    --test-data "data/processed/test.jsonl" \
    --output "results/human_eval.csv" \
    --size 20 \
    --seed 42

# --- Step 4: Summary ---
log "=== Evaluation Complete ==="
echo ""
echo "📈 Metrics summary (results/metrics.csv):"
cat results/metrics.csv
echo ""
echo "👥 Human evaluation (results/human_eval.csv):"
wc -l results/human_eval.csv
echo "   (20 samples + header; score relevance/coherence/fluency 1–5)"
echo ""
echo "📁 Generated eval outputs:"
ls -la data/eval/
