#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Remote Training Wrapper for LMM Chatbot Service
#
# Run this ON the Vast.ai GPU instance (training is never run locally):
#   bash scripts/setup_vast.sh          # once per fresh instance
#   bash scripts/train_remote.sh lora   # Train LoRA adapter
#   bash scripts/train_remote.sh qlora  # Train QLoRA adapter
#
# Assumes:
#   1. Repository is on the GPU instance (e.g. /app) with data/processed/*.jsonl
#   2. .env is present with HF_TOKEN (optional for public model)
#   3. conda env 'lmm-chatbot' exists (created by setup_vast.sh)
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

# Load environment vars
if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

: "${MODEL_NAME:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${EPOCHS:=6}"
: "${BATCH_SIZE:=4}"
: "${GRAD_ACCUM:=4}"
: "${LEARNING_RATE:=2e-4}"
: "${MAX_SEQ_LENGTH:=512}"
: "${EVAL_STEPS:=1344}"
: "${PATIENCE:=2}"
: "${SEED:=42}"
: "${SYSTEM_PROMPT:=You are a helpful and professional customer support assistant.}"
PYTHON_BIN="${PYTHON_BIN:-python}"

MODE="${1:-lora}"  # lora or qlora
shift || true

if [ "$MODE" != "lora" ] && [ "$MODE" != "qlora" ]; then
    echo "❌ Unknown mode: $MODE. Use 'lora' or 'qlora'." >&2
    echo "Usage: bash scripts/train_remote.sh [lora|qlora] [extra python args...]" >&2
    exit 1
fi

# Activate the project conda environment if available
if command -v conda >/dev/null 2>&1; then
    set +u
    # shellcheck disable=SC1091
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate lmm-chatbot
    set -u
elif [ -f "$HOME/miniconda3/bin/activate" ]; then
    set +u
    # shellcheck disable=SC1091
    source "$HOME/miniconda3/bin/activate" lmm-chatbot
    set -u
else
    echo "⚠️  conda not found; using current Python environment: $(command -v "$PYTHON_BIN")" >&2
fi

# Guard: refuse to train without a CUDA GPU
if ! "$PYTHON_BIN" -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
    echo "❌ No CUDA GPU available. Training is remote-only — run this on the Vast.ai GPU instance." >&2
    exit 1
fi

for split in train.jsonl validation.jsonl; do
    if [ ! -f "data/processed/$split" ]; then
        echo "❌ Missing data/processed/$split. Prepare locally (python -m src.data.prepare) and upload." >&2
        exit 1
    fi
done

COMMON_ARGS=(
    --train-data "data/processed/train.jsonl"
    --val-data "data/processed/validation.jsonl"
    --model-name "$MODEL_NAME"
    --system-prompt "$SYSTEM_PROMPT"
    --epochs "$EPOCHS"
    --batch-size "$BATCH_SIZE"
    --grad-accum "$GRAD_ACCUM"
    --learning-rate "$LEARNING_RATE"
    --max-seq-length "$MAX_SEQ_LENGTH"
    --eval-steps "$EVAL_STEPS"
    --patience "$PATIENCE"
    --seed "$SEED"
)

if [ "$MODE" = "lora" ]; then
    echo "=== Training LoRA adapter ==="
    "$PYTHON_BIN" -m src.training.train_lora \
        "${COMMON_ARGS[@]}" \
        --output-dir "adapters/lora" \
        "$@"
else
    echo "=== Training QLoRA adapter ==="
    "$PYTHON_BIN" -m src.training.train_qlora \
        "${COMMON_ARGS[@]}" \
        --output-dir "adapters/qlora" \
        "$@"
fi

echo ""
echo "🎯 Adapter trained. Next steps (still on the GPU instance):"
echo "  1. Evaluate:   bash scripts/eval_all.sh"
echo "  2. Fetch results: scp -r user@host:/app/adapters/lora adapters/ (and data/eval, results)"
echo "  3. Serve:      bash scripts/serve_vllm.sh"
echo "  4. UI:         streamlit run app/streamlit_app.py --server.port 8501"
