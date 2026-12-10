import json
import os
import torch
import pandas as pd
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
    
    # Evaluate on the first 100 samples to save time
    eval_subset = dataset.select(range(100)) 
    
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
                max_new_tokens=150,
                temperature=0.1, 
                do_sample=False 
            )
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        results.append({
            "instruction": user_prompt,
            "ground_truth": ground_truth,
            "generated_response": response
        })
        
    return results

def compute_metrics(results, model_name):
    print(f"Computing metrics for {model_name}...")
    predictions = [r["generated_response"] for r in results]
    references = [[r["ground_truth"]] for r in results]

    bleu = load("sacrebleu")
    rouge = load("rouge")
    bertscore = load("bertscore")

    bleu_score = bleu.compute(predictions=predictions, references=references)
    rouge_score = rouge.compute(predictions=predictions, references=[r[0] for r in references])
    bert_score = bertscore.compute(predictions=predictions, references=[r[0] for r in references], lang="en")

    return {
        "model": model_name,
        "bleu": bleu_score["score"],
        "rouge1": rouge_score["rouge1"],
        "rouge2": rouge_score["rouge2"],
        "rougeL": rouge_score["rougeL"],
        "bertscore_f1": sum(bert_score["f1"]) / len(bert_score["f1"])
    }

def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    
    dataset = load_dataset("json", data_files="data/processed/test.jsonl", split="train")

    os.makedirs("data/eval", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # 1. Evaluate Base Model
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")
    base_results = generate_responses(base_model, tokenizer, dataset, "Base Model")
    base_metrics = compute_metrics(base_results, "Base")
    
    with open("data/eval/base_outputs.json", "w") as f:
        json.dump(base_results, f, indent=4)
        
    # Free memory
    del base_model
    torch.cuda.empty_cache()

    # 2. Evaluate LoRA Model
    print("Loading LoRA model...")
    lora_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto")
    lora_model = PeftModel.from_pretrained(lora_model, "adapters/lora")
    lora_results = generate_responses(lora_model, tokenizer, dataset, "LoRA")
    lora_metrics = compute_metrics(lora_results, "LoRA")
    
    with open("data/eval/lora_outputs.json", "w") as f:
        json.dump(lora_results, f, indent=4)
        
    del lora_model
    torch.cuda.empty_cache()

    # Save Metrics to CSV
    df_metrics = pd.DataFrame([base_metrics, lora_metrics])
    df_metrics.to_csv("results/metrics.csv", index=False)
    print("\n--- Final Metrics ---")
    print(df_metrics)

if __name__ == "__main__":
    main()