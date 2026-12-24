# Architecture: LMM Chatbot Service (Remote-Training-First)

## Project Overview
This project uses a **remote-first training workflow**: data preparation is CPU-only and can run locally once, while model fine-tuning (LoRA/QLoRA) and evaluation run on a cloud GPU instance (e.g., Vast.ai). Training scripts enforce this by refusing to run without CUDA. The Streamlit chat UI talks to a remote vLLM server that serves the base model and the trained adapters.

---

## Layered Architecture (Remote-First)

### 1. Data Access Layer (`src/data/`)
- **load.py**: Loads the raw Bitext dataset from the local cache (`data/raw/`) or Hugging Face (`HF_TOKEN` optional), saves the raw DatasetDict to `data/raw/`, and returns a pandas DataFrame.
- **clean.py**: NFKC normalization, whitespace cleanup, null/empty row removal, exact `(instruction, response)` deduplication, drops the linguistic `flags` column, preserves `{{Entity}}` placeholders.
- **format.py**: Renders the **Qwen ChatML template** (`system` / `user` / `assistant`) into the training `text` column. Uses `tokenizer.apply_chat_template()` when a tokenizer is supplied, otherwise a deterministic ChatML fallback (no model download needed).
- **split.py**: Stratified 80/10/10 split by `intent` (not `category`, which is imbalanced). Writes `train.jsonl`, `validation.jsonl`, `test.jsonl` to `data/processed/`.
- **prepare.py**: End-to-end entry point: load → clean → format → split. Run with `python -m src.data.prepare`.

**Data Flow:**
```
Raw HF dataset (or data/raw/ cache)
    │
    ▼
load.py  →  clean.py  →  format.py (Qwen ChatML)  →  split.py (80/10/10 by intent)
    │                                                     │
    ▼                                                     ▼
data/raw/                                        data/processed/
                                                  train.jsonl, validation.jsonl, test.jsonl
```

### 2. Model Layer (`src/models/`)
- **generate.py**: Unified inference CLI with three modes:
  - `baseline` — `Qwen/Qwen2.5-1.5B-Instruct`, no adapter
  - `lora` — `PeftModel.from_pretrained()` from `adapters/lora/`
  - `qlora` — 4-bit NF4 base model (`BitsAndBytesConfig`) + adapter from `adapters/qlora/` (requires CUDA)
  - Formats prompts with `add_generation_prompt=True`, supports `--limit`, greedy decoding by default (`--do-sample` to sample), and writes predictions with `instruction`, `prompt`, `response`, `reference`, `mode`, `category`, `intent`.
  - CLI: `python -m src.models.generate --model lora --adapter adapters/lora --data data/processed/test.jsonl --output data/eval/lora_outputs.json`

### 3. Training Layer (`src/training/`)
Designed for **remote execution** on a Vast.ai GPU instance. Both training scripts call `require_cuda()` and exit with an error if no CUDA GPU is present.

- **common.py**: Shared LoRA config (`r=16`, `alpha=32`, `dropout=0.05`, all 7 linear projections), tokenizer loading, JSONL chat-dataset loading/tokenization, version-tolerant `TrainingArguments`/`Trainer` construction, early stopping callback.
- **train_lora.py**: LoRA fine-tuning on `data/processed/train.jsonl`, validation on `data/processed/validation.jsonl`, early stopping on `eval_loss`, saves adapter to `adapters/lora/`.
- **train_qlora.py**: QLoRA with 4-bit NF4 + double quantization, `prepare_model_for_kbit_training`, `paged_adamw_8bit`, gradient checkpointing; saves adapter to `adapters/qlora/`.

**Remote Training Workflow:**
```
Local machine (CPU only)       │  Vast.ai GPU instance
    │                          │
    │ 1. python -m src.data.prepare
    │    → data/processed/*.jsonl
    │ 2. upload repo + data/.env ──►│  /app
    │                          │  bash scripts/setup_vast.sh
    │                          │  bash scripts/train_remote.sh lora|qlora
    │                          │    → adapters/lora or adapters/qlora
    │ 3. fetch adapters ◄────────│  scp -r user@host:/app/adapters/lora adapters/
    │                          │  bash scripts/eval_all.sh
    │ 4. fetch results ◄─────────│  data/eval/*.json, results/*.csv
    │                          │  bash scripts/serve_vllm.sh
    │ 5. Streamlit UI ──────────►│  http://<vast-ip>:8000/v1
```

### 4. Evaluation Layer (`src/evaluation/`)
- **metrics.py**: Computes BLEU (sacrebleu, 0–100 scale), ROUGE-1/2/L and BERTScore (precision/recall/F1) for baseline/LoRA/QLoRA outputs; uses each prediction's `reference` field with fallback to `data/processed/test.jsonl`; writes `results/metrics.csv`.
- **human_eval.py**: Selects a reproducible 20-sample subset and writes `results/human_eval.csv` with side-by-side outputs and blank `*_relevance`, `*_coherence`, `*_fluency` (1–5) columns for manual scoring.

**Evaluation Workflow (`scripts/eval_all.sh`, GPU instance):**
```
Step 0: check CUDA + data splits + adapters
Step 1: generate predictions → data/eval/{baseline,lora,qlora}_outputs.json
Step 2: compute metrics      → results/metrics.csv
Step 3: human sample         → results/human_eval.csv (20 samples)
```
`EVAL_LIMIT` (default 100; 0 = full test split) controls how many test samples are evaluated.

### 5. Application Layer (`app/`)
- **streamlit_app.py**: Chat UI with sidebar model selector (Base model / LoRA / QLoRA mapped to vLLM model ids), chat history in `st.session_state`, clear-chat button, streaming responses from the OpenAI-compatible vLLM endpoint (`VLLM_BASE_URL`).
- **Dockerfile**: Containerizes the Streamlit app (`python:3.10-slim`). Build from repo root: `docker build -f app/Dockerfile -t lmm-chatbot-ui .`.

**Serving:**
- `bash scripts/serve_vllm.sh` on the GPU instance starts vLLM with the base model and registers adapters `lora` and `qlora`.
- Local/remote UI: `streamlit run app/streamlit_app.py --server.port 8501`.

### 6. Scripts (`scripts/`)
- **setup_vast.sh**: Bootstraps a fresh Vast.ai Ubuntu instance (system deps, optional Docker, Miniconda, `lmm-chatbot` conda env, `pip install -r requirements.txt`, HF login from `.env`).
- **train_remote.sh**: Runs on the GPU instance; activates conda env, verifies CUDA + splits, invokes `train_lora.py` or `train_qlora.py` with env-configurable hyperparameters.
- **eval_all.sh**: GPU evaluation pipeline (generation → metrics → human-eval sheet).
- **serve_vllm.sh**: Launches vLLM with `--enable-lora` and the available adapters.

### 7. Results & Persistence (`results/` & `data/`)
- **results/metrics.csv**: Per-model BLEU/ROUGE/BERTScore aggregations.
- **results/human_eval.csv**: 20-sample manual scoring sheet (relevance/coherence/fluency + notes).
- **results/training_logs/**: Optional loss/epoch logs.
- **data/eval/**: `baseline_outputs.json`, `lora_outputs.json`, `qlora_outputs.json` — generated predictions.
- **data/processed/**: `train.jsonl`, `validation.jsonl`, `test.jsonl` — stratified splits.
- **adapters/lora/**, **adapters/qlora/**: trained PEFT adapters.
- **data/raw/**: Original Bitext dataset cache (gitignored).

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Training remote-only (CUDA guard)** | Avoids local GPU limitations; 16GB+ VRAM needed for LoRA/QLoRA of a 1.5B model; scripts fail fast if run without a GPU. |
| **Data prep CPU-only and local** | JSONL splits are ~43 MB total; prepare once locally and upload to the remote instance. |
| **Qwen ChatML + `{{Entity}}` preservation** | Entity tags must be generated verbatim; stripping them destroys task utility. |
| **Stratified 80/10/10 by intent** | Categories are imbalanced (ACCOUNT=5,986 vs CANCEL=950); intent stratification keeps all 27 intents in every split. |
| **Validation split + early stopping** | Historical LoRA run overfit after epoch 4; early stopping on `eval_loss` is now the default. |
| **Unified generate/metrics/human_eval modules** | Replaces ad-hoc baseline/local-eval scripts with one reproducible pipeline that runs on GPU. |
| **vLLM LoRA serving** | Serves the base model and both PEFT adapters behind one OpenAI-compatible API; UI switches adapters by model id. |
| **Dockerfile for Streamlit** | Reproducible UI environment locally or on the remote instance. |

---

## Remote Workflow (Step-by-Step)

### Phase 0 — Prerequisites
1. Create a Vast.ai GPU instance (RTX 3090 / 24GB recommended).
2. Enable SSH access.
3. Create `.env` at project root (copy `.env.example`; `HF_TOKEN` optional for public repos).

### Phase 1 — Data Preparation (local, CPU-only)
```bash
python -m src.data.prepare
# → data/processed/train.jsonl (21,497), validation.jsonl (2,687), test.jsonl (2,688)
scp -r data/processed user@<vast-ip>:/app/data/
```

### Phase 2 — Training on Vast.ai
```bash
# On the GPU instance, inside /app:
bash scripts/setup_vast.sh
bash scripts/train_remote.sh lora      # or: qlora
# → adapters/lora/ or adapters/qlora/
```
Hyperparameters can be overridden via environment variables (`EPOCHS`, `BATCH_SIZE`, `GRAD_ACCUM`, `LEARNING_RATE`, `EVAL_STEPS`, `PATIENCE`, `RANK`, `ALPHA`, `LORA_DROPOUT`) or extra CLI args.

### Phase 3 — Evaluation on GPU
```bash
bash scripts/eval_all.sh                 # EVAL_LIMIT=100 by default
# EVAL_LIMIT=0 bash scripts/eval_all.sh  # full test split
# → data/eval/*_outputs.json, results/metrics.csv, results/human_eval.csv
```

### Phase 4 — Serving & UI
```bash
bash scripts/serve_vllm.sh               # GPU instance, port 8000
streamlit run app/streamlit_app.py --server.port 8501
```

---

## Dependencies (by Layer)

| Layer | Packages |
|-------|----------|
| Core | `torch`, `transformers`, `numpy`, `pandas`, `tqdm`, `datasets`, `huggingface_hub` |
| PEFT | `peft`, `accelerate` |
| Quantization | `bitsandbytes` (Linux/CUDA, remote only) |
| Evaluation | `evaluate`, `sacrebleu`, `rouge-score`, `bert-score` |
| UI | `streamlit`, `python-dotenv`, `openai` |
| Serving | `vllm` (install on GPU instance) |
| Remote setup | `docker` (optional), `git`, `miniconda3` |
