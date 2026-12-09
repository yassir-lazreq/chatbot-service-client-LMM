import json
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
SYSTEM_PROMPT = "You are a helpful and professional customer support assistant."

def generate_baseline():
    print(f"Loading {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )

    # Load 5 samples from the test set we created
    print("Loading test data...")
    dataset = load_dataset("json", data_files="../data/processed/test.jsonl", split="train")
    samples = dataset.select(range(5))

    results = []
    for i, item in enumerate(samples):
        # Extract just the user prompt from the formatted text to avoid double templating
        # (A simpler way is to just use the raw instruction from the dataset, but we'll extract it)
        full_text = item["text"]
        user_prompt = full_text.split("<|im_start|>user\n")[1].split("<|im_end|>")[0].strip()
        
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ]
        
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt").to(model.device)

        print(f"Generating for sample {i+1}/5...")
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True
            )
        
        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        
        results.append({
            "instruction": user_prompt,
            "baseline_response": response
        })
        print(f"IN: {user_prompt}")
        print(f"OUT: {response}\n")

    os.makedirs("../data/eval", exist_ok=True)
    with open("../data/eval/baseline_outputs.json", "w") as f:
        json.dump(results, f, indent=4)
    print("Saved to ../data/eval/baseline_outputs.json")

if __name__ == "__main__":
    generate_baseline()