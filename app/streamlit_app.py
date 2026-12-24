import os

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# vLLM OpenAI-compatible endpoint (served on the GPU instance via scripts/serve_vllm.sh)
API_BASE = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")  # vLLM does not require a real key

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful and professional customer support assistant.",
)

# Model identifiers registered in vLLM (base model + LoRA module names)
BASE_MODEL = os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
MODEL_OPTIONS = {
    "Base model": BASE_MODEL,
    "LoRA": os.getenv("VLLM_LORA_MODEL", "lora"),
    "QLoRA": os.getenv("VLLM_QLORA_MODEL", "qlora"),
}

MAX_TOKENS = int(os.getenv("CHAT_MAX_TOKENS", "256"))
TEMPERATURE = float(os.getenv("CHAT_TEMPERATURE", "0.7"))

st.set_page_config(page_title="Customer Support Bot", page_icon="🤖")
st.title("🤖 Customer Support Assistant")

client = OpenAI(base_url=API_BASE, api_key=API_KEY)

# Sidebar: adapter selector + clear chat
with st.sidebar:
    st.header("Model")
    selected_label = st.selectbox("Adapter", list(MODEL_OPTIONS.keys()))
    selected_model = MODEL_OPTIONS[selected_label]
    st.caption(f"vLLM model id: `{selected_model}`")
    if st.button("Clear chat"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("How can I help you today?"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""

        try:
            response = client.chat.completions.create(
                model=selected_model,
                messages=st.session_state.messages,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                stream=True,
            )

            for chunk in response:
                if chunk.choices and chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")

            message_placeholder.markdown(full_response)

        except Exception as e:
            st.error(f"Error connecting to vLLM at {API_BASE}: {e}")
            full_response = "Sorry, I am unable to connect to the backend model."

    st.session_state.messages.append({"role": "assistant", "content": full_response})
