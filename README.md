# Customer Support LLM Chatbot (Qwen2.5-1.5B)

## Project Overview
Fine-tuning the **Qwen2.5-1.5B-Instruct** model on the **Bitext Customer Support Dataset** to create a specialized customer service chatbot. The project compares the base model against **LoRA** and **QLoRA** fine-tuning.

## Dataset
- **Source:** Bitext Customer Support LLM Chatbot Training Dataset
- **Size:** 26,872 pairs (10 categories, 27 intents).
- **Preprocessing:** Applied text normalization, fixed 391 unique entity tags (e.g., `{{Order Number}}`), dropped linguistic flags, and wrapped in Qwen Chat Template. Split 80/10/10.

## Training Details
- **Base Model:** Qwen/Qwen2.5-1.5B-Instruct
- **LoRA Config:** `r=16`, `alpha=32`, `dropout=0.05`, targeting all linear layers.
- **QLoRA Config:** 4-bit NF4 quantization + Double Quantization + `paged_adamw_8bit`.
- **Hardware:** Nvidia RTX 3090 (24GB VRAM).

### Results (5-sample Evaluation)
*Note: Evaluated on CPU due to cloud GPU time limits.*

| Model | BLEU | ROUGE-L | Training Time | VRAM Usage |
|-------|------|---------|---------------|------------|
| Base  | 5.52 | 0.18    | -             | -          |
| LoRA  | **14.58** | **0.32** | ~5h 10m       | ~18 GB     |
| QLoRA | -    | -       | ~1 epoch      | ~8 GB      |

**Analysis of Overfitting:**
During LoRA training, the training loss dropped to 0.20, but the validation loss hit a minimum of **0.56 at Epoch 4** and rose to 0.97 by Epoch 10. This indicates overfitting. In a production environment, Early Stopping would be used at Epoch 4-5. The final LoRA model saved is the Epoch 10 checkpoint, but the Epoch 4 checkpoint was also preserved for comparison.

**QLoRA Experiment:**
QLoRA reduced VRAM usage from ~18GB to ~8GB. Due to hardware time constraints, the QLoRA run was stopped after 1 epoch (eval_loss: 0.58). The 1-epoch adapter is saved in `adapters/qlora_checkpoint_epoch1/`.

## Deployment & Inference (vLLM)
*(Note: vLLM requires a CUDA GPU. The following steps outline the production setup).*
- **vLLM:** Deploys the model using PagedAttention and Continuous Batching. Run `vllm serve Qwen/Qwen2.5-1.5B-Instruct --enable-lora --lora-modules lora=/path/to/adapters/lora`.
- **Streamlit:** Connects to the vLLM OpenAI-compatible API.
- **Docker:** The `app/Dockerfile` containers the Streamlit UI.

## Repository Structure
- `data/`: Processed JSONL splits.
- `src/data/`: Preprocessing scripts.
- `src/training/`: `train_lora.py` and `train_qlora.py`.
- `src/evaluation/`: Evaluation scripts.
- `adapters/`: Saved LoRA and QLoRA weights.
- `app/`: Streamlit UI and Dockerfile.
- `notebooks/`: Data exploration and local evaluation.