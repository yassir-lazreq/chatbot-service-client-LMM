import streamlit as st
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# Configure the vLLM API endpoint
API_BASE = os.getenv("VLLM_BASE_URL", "http://localhost:8000/v1")
API_KEY = "EMPTY" # vLLM doesn't require a real API key

st.set_page_config(page_title="Customer Support Bot", page_icon="🤖")
st.title("🤖 Customer Support Assistant")

# Initialize the OpenAI client for vLLM
client = OpenAI(base_url=API_BASE, api_key=API_KEY)

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful and professional customer support assistant."}
    ]

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    if message["role"] != "system":
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

# React to user input
if prompt := st.chat_input("How can I help you today?"):
    # Display user message in chat message container
    st.chat_message("user").markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Display assistant response in chat message container
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        try:
            # Call the vLLM API
            response = client.chat.completions.create(
                model=os.getenv("VLLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"),
                messages=st.session_state.messages,
                max_tokens=150,
                temperature=0.7,
                stream=True
            )
            
            # Stream the response
            for chunk in response:
                if chunk.choices[0].delta.content:
                    full_response += chunk.choices[0].delta.content
                    message_placeholder.markdown(full_response + "▌")
                    
            message_placeholder.markdown(full_response)
            
        except Exception as e:
            st.error(f"Error connecting to vLLM: {e}")
            full_response = "Sorry, I am unable to connect to the backend model."

    # Add assistant response to chat history
    st.session_state.messages.append({"role": "assistant", "content": full_response})