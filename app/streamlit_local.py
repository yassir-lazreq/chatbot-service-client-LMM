"""
Local CPU fallback UI for the Customer Support Chatbot.

Loads Qwen2.5-1.5B-Instruct + a PEFT adapter (LoRA or QLoRA) directly with
transformers, without vLLM. Works on CPU, but generation is slow
(~2–5 s/token). For real-time use, prefer app/streamlit_app.py + vLLM on GPU.

Run locally:
    streamlit run app/streamlit_local.py
"""

import os
import torch
import streamlit as st
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

load_dotenv()

MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful and professional customer support assistant.",
)
MAX_NEW_TOKENS = int(os.getenv("LOCAL_MAX_NEW_TOKENS", "120"))

ADAPTERS = {
    "Base model": None,
    "LoRA": "adapters/lora",
    "QLoRA": "adapters/qlora",
}

st.set_page_config(page_title="Customer Support Bot (Local CPU)", page_icon="🤖")
st.title("🤖 Customer Support Assistant — Local CPU")
st.caption("Slow on CPU (~2–5 s/token). For fast inference use vLLM on GPU.")


@st.cache_resource(show_spinner="Loading model on CPU (first run is slow)...")
def load_model(adapter_label: str):
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )

    adapter_path = ADAPTERS[adapter_label]
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return tokenizer, model


with st.sidebar:
    st.header("Model")
    selected_label = st.selectbox("Adapter", list(ADAPTERS.keys()))
    if st.button("Clear chat"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

if prompt := st.chat_input("How can I help you today?"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            tokenizer, model = load_model(selected_label)

            chat_messages = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages
            ]

            text = tokenizer.apply_chat_template(
                chat_messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer([text], return_tensors="pt")

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                )

            full_response = tokenizer.decode(
                outputs[0][inputs.input_ids.shape[1]:],
                skip_special_tokens=True,
            )
            message_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Local inference failed: {e}")
            full_response = "Sorry, the local model failed to generate a response."

    st.session_state.messages.append({"role": "assistant", "content": full_response})