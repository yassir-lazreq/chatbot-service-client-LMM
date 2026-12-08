# Chatbot Service Client LLM

Scaffold for preparing the Bitext dataset, fine-tuning Qwen2.5-1.5B-Instruct
with LoRA/QLoRA, evaluating model outputs, and serving a chatbot with Streamlit.

## Project layout

- `data/`: raw data, processed JSONL splits, and evaluation outputs.
- `notebooks/`: exploratory analysis.
- `src/`: data, model, training, and evaluation modules.
- `adapters/`: saved LoRA and QLoRA adapters.
- `app/`: Streamlit application and container definition.
- `scripts/`: environment setup and evaluation entry points.
- `results/`: training logs and evaluation reports.
- `docs/`: architecture notes and screenshots.

This repository is an initial scaffold. Implement the marked pipeline stages
before running training or evaluation. Keep large datasets, model weights, and
local secrets out of version control.

## Setup

1. Create and activate a Python environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and set any local paths or optional tokens.
4. Place the source dataset in `data/raw/`.

The training and evaluation modules are currently placeholders.
