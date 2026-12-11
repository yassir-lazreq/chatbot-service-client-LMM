import json
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from evaluate import load
from tqdm import tqdm

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."

def generate_responses(model, tokenizer, dataset, adapter_name):
    print(f"Generating responses using {adapter_name}...")
    results = []
    eval_subset = dataset.select(range(5)) # Only 5 samples for CPU speed
    
    for item in tqdm(eval_subset):
        full_text = item["text"]
        user_prompt = full_text.split("<|im_start|>user\n")[1].split("<|im_end|>")[0].strip()
        ground_truth = full_text.split("<|im_start|>assistant\n")[1].split("<|im_end|>")[0].strip()

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=100, # Reduced for CPU speed
                temperature=0.1, 
                do_sample=False 
            )
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        results.append({"generated_response": response, "ground_truth": ground_truth})
        
    return results

def compute_metrics(results, model_name):
    print(f"Computing metrics for {model_name}...")
    predictions = [r["generated_response"] for r in results]
    references = [[r["ground_truth"]] for r in results]

    bleu = load("sacrebleu")
    rouge = load("rouge")

    # BLEU and ROUGE
    bleu_score = bleu.compute(predictions=predictions, references=references)
    rouge_score = rouge.compute(predictions=predictions, references=[r[0] for r in references])

    return {
        "model": model_name,
        "bleu": bleu_score["score"],
        "rougeL": rouge_score["rougeL"],
    }

def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    dataset = load_dataset("json", data_files="data/processed/test.jsonl", split="train")
    
    # 1. Base Model
    print("Loading base model (CPU)...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, device_map="cpu")
    base_results = generate_responses(base_model, tokenizer, dataset, "Base")
    base_metrics = compute_metrics(base_results, "Base")
    
    # 2. LoRA Model
    print("Loading LoRA model (CPU)...")
    lora_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.float32, device_map="cpu")
    lora_model = PeftModel.from_pretrained(lora_model, "adapters/lora")
    lora_results = generate_responses(lora_model, tokenizer, dataset, "LoRA")
    lora_metrics = compute_metrics(lora_results, "LoRA")

    print("\n--- Final Metrics (5 samples) ---")
    print(f"Base: BLEU={base_metrics['bleu']:.2f}, ROUGE-L={base_metrics['rougeL']:.2f}")
    print(f"LoRA: BLEU={lora_metrics['bleu']:.2f}, ROUGE-L={lora_metrics['rougeL']:.2f}")

if __name__ == "__main__":
    main()