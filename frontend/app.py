
import streamlit as st
import requests
from PIL import Image
import io
import base64
import json

def svg_to_base64(path):
    try:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    except FileNotFoundError:
        # Fallback if logo is missing during testing
        return ""

# --- APP CONFIGURATION ---
st.set_page_config(page_title="AskQ", page_icon="./assets/app_logo.svg", layout="centered")
logo_base64 = svg_to_base64("./assets/app_logo.svg")

st.markdown(
    f"""
    <div style="display:flex; align-items:center; gap:12px;">
        <img src="data:image/svg+xml;base64,{logo_base64}" width="40">
        <h1 style="margin:0;">AskQ</h1>
    </div>
    """,
    unsafe_allow_html=True
)

# Sidebar for API config
with st.sidebar:
    st.header("Connection")
    api_url = st.text_input("Ngrok URL:", placeholder="https://xxxx.ngrok-free.dev")
    
    st.divider()
    context_limit = st.slider("Memory Limit (Last N messages)", 2, 20, 10)
    
    if st.button("Clear History"):
        st.session_state.messages = []
        st.rerun()

# Initialize session states
if "messages" not in st.session_state:
    st.session_state.messages = []
if "editing_index" not in st.session_state:
    st.session_state.editing_index = None

# --- REUSABLE API FUNCTION WITH CONTEXT ---
def call_qwen_api(text, image_bytes=None, history=[]):
    if not api_url:
        st.error("Missing Ngrok URL!")
        return None
    try:
        url = f"{api_url.rstrip('/')}/infer"
        
        # 1. Prepare simplified text-only history for the backend
        # We strip images from old turns to save VRAM and bandwidth
        formatted_history = []
        for msg in history[-context_limit:]:
            formatted_history.append({
                "role": msg["role"],
                "content": [{"type": "text", "text": msg["content"]}]
            })
        
        # 2. Setup Multipart Form Data
        form_data = {
            "question": text,
            "history": json.dumps(formatted_history) # Send context as JSON string
        }
        
        files = {"image": ("img.jpg", image_bytes, "image/jpeg")} if image_bytes else None
        
        response = requests.post(url, data=form_data, files=files, timeout=120)
        
        if response.status_code == 200:
            return response.json().get("answer", "No response from model.")
        else:
            return f"Error {response.status_code}: {response.text}"
            
    except Exception as e:
        return f"Connection Error: {str(e)}"

# --- DISPLAY CHAT HISTORY ---
for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and st.session_state.editing_index == i:
            new_text = st.text_area("Edit your prompt:", value=msg["content"])
            col1, col2 = st.columns(2)
            if col1.button("Save & Resend", type="primary"):
                st.session_state.messages[i]["content"] = new_text
                # Fork history: remove everything after this edited message
                st.session_state.messages = st.session_state.messages[:i+1]
                st.session_state.editing_index = None
                
                with st.spinner("Resending with context..."):
                    # Get history prior to this message
                    prior_history = st.session_state.messages[:i]
                    img_data = st.session_state.messages[i].get("image")
                    ans = call_qwen_api(new_text, img_data, prior_history)
                    st.session_state.messages.append({"role": "assistant", "content": ans})
                st.rerun()
            
            if col2.button("Cancel"):
                st.session_state.editing_index = None
                st.rerun()
        
        else:
            st.markdown(msg["content"])
            if "image" in msg:
                st.image(msg["image"], width=300)
            
            if msg["role"] == "user":
                if st.button(f"Edit", key=f"edit_{i}", icon=":material/edit:"):
                    st.session_state.editing_index = i
                    st.rerun()

# --- MAIN CHAT INPUT ---
prompt_data = st.chat_input("Your query here...", accept_file=True, file_type=["png", "jpg", "jpeg"])

if prompt_data:
    user_text = prompt_data.text
    uploaded_file = prompt_data.files[0] if prompt_data.files else None
    image_bytes = uploaded_file.getvalue() if uploaded_file else None

    # Save user message to history
    user_msg = {"role": "user", "content": user_text}
    if image_bytes: user_msg["image"] = image_bytes
    
    # Store history *before* adding the new message to send to API
    current_history = list(st.session_state.messages)
    st.session_state.messages.append(user_msg)
    
    with st.chat_message("user"):
        st.markdown(user_text)
        if image_bytes: st.image(image_bytes, width=300)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = call_qwen_api(user_text, image_bytes, current_history)
            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})