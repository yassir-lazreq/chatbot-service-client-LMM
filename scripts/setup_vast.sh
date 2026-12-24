#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Vast.ai GPU Instance Setup for LMM Chatbot Training
# ==============================================================================
# Prepares a fresh Vast.ai Ubuntu GPU instance for:
#   1. Python environment with all dependencies
#   2. HuggingFace authentication
#   3. Data preparation / training readiness
#
# Run AFTER the instance is created and SSH is available:
#   git clone <your-repo-url> /app && cd /app
#   bash scripts/setup_vast.sh
# ==============================================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"

echo "=== Vast.ai Setup Started (project: $PROJECT_ROOT) ==="

# 1. Update & install base packages
echo "[1/7] Updating package lists..."
apt-get update -y
apt-get upgrade -y

echo "[2/7] Installing system dependencies..."
apt-get install -y --no-install-recommends \
    git \
    curl \
    wget \
    ca-certificates \
    libgomp1 \
    software-properties-common

# 3. Install Docker (if not present) — optional for isolated UI serving
echo "[3/7] Installing Docker..."
if ! command -v docker >/dev/null 2>&1; then
    curl -fsSL https://get.docker.com -o get-docker.sh
    sh get-docker.sh
    usermod -aG docker "$USER" || true
fi

echo "[4/7] Installing Docker Compose..."
apt-get install -y docker-compose || \
    curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose || true

# 5. Install Miniconda / Conda environment
echo "[5/7] Setting up Miniconda..."
if [ ! -d "$HOME/miniconda3" ]; then
    wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O miniconda.sh
    bash miniconda.sh -b -p "$HOME/miniconda3"
    rm miniconda.sh
fi
export PATH="$HOME/miniconda3/bin:$PATH"
conda init bash || true

# Create project-specific conda environment (pip installs pinned deps below)
if ! conda env list | grep -qE '^lmm-chatbot[[:space:]]'; then
    conda create -y -q -n lmm-chatbot python=3.11 pip
fi
set +u
# shellcheck disable=SC1091
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate lmm-chatbot
set -u

# 6. Install Python packages from requirements.txt
echo "[6/7] Installing Python dependencies..."
python -m pip install --upgrade pip
if [ -f "$PROJECT_ROOT/requirements.txt" ]; then
    python -m pip install -r "$PROJECT_ROOT/requirements.txt"
else
    echo "⚠️  $PROJECT_ROOT/requirements.txt not found; skipping pip install."
fi

# 7. HuggingFace authentication (optional for public models)
echo "[7/7] Configuring HuggingFace token..."
if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/.env"
    set +a
fi
if [ -z "${HF_TOKEN:-}" ]; then
    echo "⚠️  HF_TOKEN not set. Public Qwen/Bitext downloads still work; set it in .env if needed."
else
    HF_TOKEN="$HF_TOKEN" python -c "import os; from huggingface_hub import login; login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)"
fi

echo ""
echo "=== Setup Complete ==="
echo "✓ Docker installed (optional)"
echo "✓ Conda env 'lmm-chatbot' created and activated"
echo "✓ Python packages installed"
echo "✓ HF authentication configured"
echo ""
echo "Next steps:"
echo "  1. Ensure data splits exist: ls data/processed/{train,validation,test}.jsonl"
echo "     (or run locally: python -m src.data.prepare, then upload data/processed/)"
echo "  2. Train on GPU:  bash scripts/train_remote.sh lora   (or: qlora)"
echo "  3. Evaluate:      bash scripts/eval_all.sh"
echo "  4. Serve + UI:    bash scripts/serve_vllm.sh"
