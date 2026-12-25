#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Serve Qwen2.5-1.5B-Instruct + LoRA/QLoRA adapters with vLLM (GPU instance)
# ==============================================================================
# Exposes an OpenAI-compatible endpoint on port 8000:
#   - base model: $VLLM_MODEL
#   - adapters:   "lora" and "qlora" (module names used by the Streamlit app)
#
# Usage:
#   bash scripts/serve_vllm.sh
# ==============================================================================

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$PROJECT_ROOT"

if [ -f ".env" ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

: "${MODEL_NAME:=Qwen/Qwen2.5-1.5B-Instruct}"
: "${VLLM_PORT:=8000}"
: "${VLLM_MAX_MODEL_LEN:=4096}"
: "${VLLM_GPU_MEMORY_UTILIZATION:=0.90}"

if ! command -v vllm >/dev/null 2>&1; then
    echo "❌ vllm not found. Install it on the GPU instance: pip install vllm" >&2
    exit 1
fi

ADAPTER_MODULES=()
if [ -f "adapters/lora/adapter_config.json" ]; then
    ADAPTER_MODULES+=("lora=${PROJECT_ROOT}/adapters/lora")
fi
if [ -f "adapters/qlora/adapter_config.json" ]; then
    ADAPTER_MODULES+=("qlora=${PROJECT_ROOT}/adapters/qlora")
fi

ADAPTER_ARGS=()
if [ "${#ADAPTER_MODULES[@]}" -gt 0 ]; then
    ADAPTER_ARGS+=(
        --enable-lora
        --max-loras "${#ADAPTER_MODULES[@]}"
        --max-lora-rank 16
        --lora-modules "${ADAPTER_MODULES[@]}"
    )
else
    echo "⚠️  No adapters found under adapters/lora or adapters/qlora; serving base model only." >&2
fi

echo "=== Starting vLLM server ==="
echo "Base model: $MODEL_NAME"
echo "Adapters:   ${ADAPTER_ARGS[*]:-none}"
echo "Endpoint:   http://0.0.0.0:${VLLM_PORT}/v1"

exec vllm serve "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port "$VLLM_PORT" \
    --max-model-len "$VLLM_MAX_MODEL_LEN" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    "${ADAPTER_ARGS[@]}"
