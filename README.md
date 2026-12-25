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
- Adapters are saved to `adapters/lora/` and `adapters/qlora/` and synced back to the repo after training.

## Evaluation
Run on the GPU instance after adapters exist:

```bash
bash scripts/eval_all.sh                 # default: 100 test samples
EVAL_LIMIT=0 bash scripts/eval_all.sh    # full test split
```

The pipeline generates `data/eval/{baseline,lora,qlora}_outputs.json`, computes BLEU (sacrebleu 0–100), ROUGE-1/2/L and BERTScore into `results/metrics.csv`, and builds `results/human_eval.csv` (20 reproducible samples; relevance/coherence/fluency scored 1–5 per model).

### Results

**GPU evaluation on 100 held-out test samples** (`EVAL_LIMIT=100`, RTX 3090, generated with `bash scripts/eval_all.sh`; full precision values in `results/metrics.csv`):

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | BERTScore-F1 | Training | VRAM Usage |
|-------|------|---------|---------|---------|--------------|----------|------------|
| Base  | 6.64  | 0.366 | 0.097 | 0.194 | 0.859 | -        | -          |
| LoRA  | 20.92 | 0.491 | 0.258 | 0.326 | 0.894 | ~5h 10m (10 epochs) | ~18 GB |
| **QLoRA** | **30.98** | **0.579** | **0.305** | **0.413** | **0.919** | ~4h 55m (best epoch 3 of 5, early stop) | ~8 GB |

- BLEU is corpus BLEU on the 0–100 scale (sacrebleu); ROUGE and BERTScore (roberta-large) are on the 0–1 scale.
- QLoRA (epoch-3 adapters in `adapters/qlora/`) outperforms both the base model and the LoRA adapter on every metric.

**20-sample human-evaluation sheet** (`results/human_eval.csv`, seed 42, scored 1–5). These scores were filled by the AI coding assistant (LLM-assisted review), not by human annotators:

| Model | Relevance | Coherence | Fluency |
|-------|-----------|-----------|---------|
| Base  | 2.95 | 4.30 | 4.90 |
| LoRA  | 3.95 | 2.90 | 3.55 |
| **QLoRA** | **4.75** | **4.90** | **4.85** |

LoRA's lower coherence/fluency comes from 7/20 responses degenerating into leaked multi-turn dialogue, hashtags/emojis or other languages, and several truncations; QLoRA produced no degenerate responses. Full per-sample scores and notes are in `results/human_eval.csv`.

- Earlier **5-sample CPU check** values (`notebooks/02_evaluation.ipynb`: Base BLEU 5.52 / ROUGE-L 0.18, LoRA BLEU 14.58 / ROUGE-L 0.32) are superseded by the GPU evaluation above and kept for reference only.

**QLoRA retraining (RTX 3090, 4-bit NF4 + `paged_adamw_8bit`):**
- Config: `r=16`, `alpha=32`, dropout `0.05`, lr `2e-4` cosine, effective batch 16 (4 × 4), `max_seq_length=512`, evaluated once per epoch (1,344 steps), early stopping patience 2.
- Validation `eval_loss`: epoch 1 `0.5786`, epoch 2 `0.5566`, **epoch 3 `0.5503` (best)**, epoch 4 `0.5574`, epoch 5 `0.5851` → early stop at epoch 5.
- Train loss `0.4946`; runtime ~4h 55m. The best epoch-3 adapter is saved in `adapters/qlora/` (with tokenizer files). The earlier 1-epoch adapter is backed up on the GPU instance as `adapters/qlora_epoch1_backup/`.

**Overfitting analysis (LoRA):**
Training loss dropped to 0.20, while validation loss reached a minimum of **0.56 at Epoch 4** and rose to 0.97 by Epoch 10. Early stopping is now enabled by default (`--patience 2`) to stop near that point.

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

### Serving UI screenshots (vLLM + Streamlit)

| Base model | LoRA adapter | QLoRA adapter |
|------------|--------------|---------------|
| ![Base model](docs/screenshots/base_model.png) | ![LoRA](docs/screenshots/lora.png) | ![QLoRA](docs/screenshots/qlora.png) |

### Local CPU inference (merged QLoRA via Ollama)
vLLM needs a CUDA GPU, so for local use on a CPU-only machine the best QLoRA adapter is merged into the base model, converted to GGUF, quantized to `Q4_K_M` and imported into [Ollama](https://ollama.com). Ollama serves it through an OpenAI-compatible API (`http://localhost:11434/v1`), so any OpenAI client can use it without a GPU.

> Note: Ollama's `ADAPTER` directive did not work for this adapter, so the merge is done offline with PEFT math and the result is served as a standalone model.
> `Q4_K_M` model size: **~940 MB** (986 MB in Ollama, ~1.2 GB loaded at `num_ctx 4096` per `ollama ps`); measured on an i5-1135G7 CPU at **~7–10 tokens/s**.

```powershell
# 1. Merge the QLoRA adapter into the Qwen2.5-1.5B-Instruct base (streaming, low RAM; ~3 GB output)
.\.venv\Scripts\python.exe scripts\merge_adapter.py `
    --base Qwen/Qwen2.5-1.5B-Instruct `
    --adapter adapters/qlora `
    --output models/qwen2.5-1.5b-qlora-merged

# 2. Convert to GGUF (llama.cpp b4500 tools + convert_hf_to_gguf.py from the same tag)
.\.venv\Scripts\python.exe -m pip install gguf sentencepiece
python convert_hf_to_gguf.py models/qwen2.5-1.5b-qlora-merged `
    --outfile models/qwen2.5-1.5b-qlora-f16.gguf --outtype f16
# The converter only supports f32/f16/bf16/q8_0, and llama-quantize cannot requantize q8_0,
# so go through f16 first and quantize down to Q4_K_M.
llama-quantize.exe models\qwen2.5-1.5b-qlora-f16.gguf models\qwen2.5-1.5b-qlora-q4_k_m.gguf Q4_K_M

# 3. Register the model in Ollama (uses the committed Modelfile)
ollama create customer-support-qlora -f Modelfile
```

The committed `Modelfile` defaults to the system prompt used in training, temperature `0.7`, top-p `0.8`, top-k `20`, `num_ctx 4096`. The GGUF also carries the official Qwen ChatML chat template.

Smoke test through the OpenAI-compatible endpoint:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
resp = client.chat.completions.create(
    model="customer-support-qlora",
    messages=[
        {"role": "system", "content": "You are a helpful and professional customer support assistant."},
        {"role": "user", "content": "I can't remember my account password, where to reset it?"},
    ],
    temperature=0.7,
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

`app/streamlit_app.py` can also point at Ollama: set `VLLM_BASE_URL=http://localhost:11434/v1`, `VLLM_API_KEY=ollama`, `VLLM_QLORA_MODEL=customer-support-qlora` in `.env`. Streaming and multi-turn chat work. For maximum fidelity, rebuild the GGUF as `Q8_0` (1.6 GB, ~5 tokens/s) instead of `Q4_K_M`.

## Repository Structure
- `Modelfile`: Ollama model definition for the locally merged QLoRA (Q4_K_M GGUF in gitignored `models/`).
- `data/raw/`: cached raw HF dataset (gitignored).
- `data/processed/`: `train.jsonl`, `validation.jsonl`, `test.jsonl` (CPU-prepared, uploaded to remote).
- `data/eval/`: generated model predictions (`baseline/lora/qlora_outputs.json`).
- `src/data/`: `load.py`, `clean.py`, `format.py`, `split.py`, `prepare.py`.
- `src/models/`: `generate.py` (baseline / LoRA / QLoRA inference).
- `src/training/`: `common.py`, `train_lora.py`, `train_qlora.py` (remote GPU only).
- `src/evaluation/`: `metrics.py`, `human_eval.py`.
- `adapters/`: trained LoRA adapter (`adapters/lora/`) and QLoRA adapter (`adapters/qlora/`).
- `scripts/`: `setup_vast.sh`, `train_remote.sh`, `eval_all.sh`, `serve_vllm.sh`, `merge_adapter.py` (local CPU merge of the QLoRA adapter).
- `app/`: Streamlit UI (`streamlit_app.py` for vLLM/Ollama OpenAI endpoints, `streamlit_local.py` for local transformers CPU fallback) and Dockerfile.
- `results/`: `metrics.csv`, `human_eval.csv`, training logs (created by eval/training runs).
- `notebooks/`: `01_data_exploration.ipynb`; `02_evaluation.ipynb` (legacy local CPU evaluation).
- `docs/`: `architecture_notes.md`; `screenshots/` (Streamlit UI with Base / LoRA / QLoRA served via vLLM).
