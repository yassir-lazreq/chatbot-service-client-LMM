# Customer Support LLM Chatbot (Qwen2.5-1.5B)

## Project Overview
Fine-tuning **Qwen/Qwen2.5-1.5B-Instruct** on the **Bitext Customer Support Dataset** to create a specialized customer service chatbot. The project compares the base model against **LoRA** and **QLoRA** fine-tuning.

**Remote-first workflow:** training and evaluation run on a cloud GPU instance (Vast.ai); nothing is trained locally. Data preparation is CPU-only and can be done once locally, then the small JSONL splits are uploaded to the GPU instance.

## Dataset
- **Source:** `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
- **Size:** 26,872 instruction/response pairs (11 categories, 27 intents).
- **Preprocessing:** NFKC normalization, whitespace cleanup, `{{Entity}}` placeholders preserved (391 unique tags such as `{{Order Number}}`), linguistic `flags` dropped, wrapped in the Qwen ChatML template with the customer-support system prompt.
- **Splits (stratified by intent, seed 42):** 80/10/10 → 21,497 train / 2,687 validation / 2,688 test (`data/processed/{train,validation,test}.jsonl`).

## Remote Training (Vast.ai GPU)
Training scripts refuse to run without a CUDA GPU.

```bash
# 1. Local (CPU-only, optional): build the processed splits
python -m src.data.prepare

# 2. On the GPU instance: clone repo + upload data/.env, then bootstrap
bash scripts/setup_vast.sh

# 3. Train (LoRA or QLoRA)
bash scripts/train_remote.sh lora
bash scripts/train_remote.sh qlora
```

- **Base Model:** Qwen/Qwen2.5-1.5B-Instruct
- **LoRA Config:** `r=16`, `alpha=32`, `dropout=0.05`, targeting all linear layers (`q/k/v/o/gate/up/down_proj`), effective batch size 16 (4 × 4 grad accumulation), lr `2e-4`, early stopping on validation loss.
- **QLoRA Config:** 4-bit NF4 quantization + double quantization + `paged_adamw_8bit` + gradient checkpointing.
- **Hardware used:** Nvidia RTX 3090 (24GB VRAM).
- Adapters are saved to `adapters/lora/` and `adapters/qlora/`. Fetch them back with `scp -r user@host:/app/adapters/lora adapters/`.

## Evaluation
Run on the GPU instance after adapters exist:

```bash
bash scripts/eval_all.sh                 # default: 100 test samples
EVAL_LIMIT=0 bash scripts/eval_all.sh    # full test split
```

The pipeline generates `data/eval/{baseline,lora,qlora}_outputs.json`, computes BLEU (sacrebleu 0–100), ROUGE-1/2/L and BERTScore into `results/metrics.csv`, and builds `results/human_eval.csv` (20 reproducible samples; relevance/coherence/fluency scored 1–5 per model).

### Results (legacy 5-sample CPU check)
*Historical results from `notebooks/02_evaluation.ipynb` (kept for reference). Re-run `scripts/eval_all.sh` on GPU for full/current numbers.*

| Model | BLEU | ROUGE-L | Training Time | VRAM Usage |
|-------|------|---------|---------------|------------|
| Base  | 5.52 | 0.18    | -             | -          |
| LoRA  | **14.58** | **0.32** | ~5h 10m       | ~18 GB     |
| QLoRA | -    | -       | ~1 epoch      | ~8 GB      |

**Overfitting analysis (LoRA):**
Training loss dropped to 0.20, while validation loss reached a minimum of **0.56 at Epoch 4** and rose to 0.97 by Epoch 10. Early stopping is now enabled by default (`--patience 2`) to stop near that point.

**QLoRA status:**
QLoRA reduced VRAM usage from ~18GB to ~8GB. The 1-epoch adapter (`eval_loss: 0.58`) is saved in `adapters/qlora/` (renamed from the browser-download checkpoint files). It has **not been evaluated yet**; run `scripts/eval_all.sh` on the GPU to populate its row.

## Deployment & Inference (vLLM + Streamlit)
vLLM requires a CUDA GPU. On the GPU instance:

```bash
bash scripts/serve_vllm.sh   # serves base model + LoRA/QLoRA adapters on :8000
```

This registers the base model plus LoRA modules `lora` and `qlora` (`--enable-lora --lora-modules ...`). The Streamlit UI connects to the OpenAI-compatible endpoint and lets the user switch between Base / LoRA / QLoRA:

```bash
streamlit run app/streamlit_app.py --server.port 8501
```

- `VLLM_BASE_URL`, `VLLM_MODEL`, `VLLM_LORA_MODEL`, `VLLM_QLORA_MODEL` configure the app (see `.env.example`).
- `app/Dockerfile` containerizes the Streamlit UI (build from repo root: `docker build -f app/Dockerfile -t lmm-chatbot-ui .`).

## Repository Structure
- `data/raw/`: cached raw HF dataset (gitignored).
- `data/processed/`: `train.jsonl`, `validation.jsonl`, `test.jsonl` (CPU-prepared, uploaded to remote).
- `data/eval/`: generated model predictions (`baseline/lora/qlora_outputs.json`).
- `src/data/`: `load.py`, `clean.py`, `format.py`, `split.py`, `prepare.py`.
- `src/models/`: `generate.py` (baseline / LoRA / QLoRA inference).
- `src/training/`: `common.py`, `train_lora.py`, `train_qlora.py` (remote GPU only).
- `src/evaluation/`: `metrics.py`, `human_eval.py`.
- `adapters/`: trained LoRA adapter (`adapters/lora/`) and QLoRA adapter (`adapters/qlora/`).
- `scripts/`: `setup_vast.sh`, `train_remote.sh`, `eval_all.sh`, `serve_vllm.sh`.
- `app/`: Streamlit UI and Dockerfile.
- `results/`: `metrics.csv`, `human_eval.csv`, training logs (created by eval/training runs).
- `notebooks/`: `01_data_exploration.ipynb`; `02_evaluation.ipynb` (legacy local CPU evaluation).
- `docs/`: `architecture_notes.md`.
