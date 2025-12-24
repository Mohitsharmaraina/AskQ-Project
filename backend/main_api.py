import os
import torch
import nest_asyncio
import uvicorn
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Form
from pyngrok import ngrok
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor, BitsAndBytesConfig
from peft import PeftModel
from huggingface_hub import login
from kaggle_secrets import UserSecretsClient
from typing import Optional, List
import json

# Initialize the Kaggle Secrets client
user_secrets = UserSecretsClient()

# Retrieve your tokens securely
HF_TOKEN = user_secrets.get_secret("HF_TOKEN")
NGROK_TOKEN = user_secrets.get_secret("NGROK_TOKEN")

login(token=HF_TOKEN)
ngrok.set_auth_token(NGROK_TOKEN)

BASE_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
LORA_MODEL = "Mohit-02/qwen2-vl-2b-chartqa-lora"
OFFLOAD_DIR = "model_offload"
os.makedirs(OFFLOAD_DIR, exist_ok=True)

# 2. LOAD MODEL (Quantized for Colab T4 GPU)
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True
)

print("Loading model... this may take a few minutes.")
base_model = Qwen2VLForConditionalGeneration.from_pretrained(
    BASE_MODEL,
    device_map="auto",
    quantization_config=quant_config,
    dtype=torch.float16,
    offload_folder=OFFLOAD_DIR,
    trust_remote_code=True
)

model = PeftModel.from_pretrained(base_model, LORA_MODEL, offload_folder=OFFLOAD_DIR)
model.eval()
processor = AutoProcessor.from_pretrained(LORA_MODEL)

# 3. FASTAPI APP
app = FastAPI()

@app.post("/infer")
async def infer(
    image: Optional[UploadFile] = File(None), 
    question: str = Form(...),
    history: str = Form("[]") # <--- Add this to catch the context from Streamlit
):
    # 1. Parse the incoming history (JSON string -> Python List)
    try:
        messages = json.loads(history)
        print(f"DEBUG: Received history with {len(messages)} turns")
    except:
        print(f"DEBUG: Error parsing history: {e}")
        messages = []

    # 2. Prepare the current user message
    current_content = []
    img = None
    
    if image:
        img = Image.open(image.file).convert("RGB")
        # Add image to the current content turn
        current_content.append({"type": "image", "image": img})
    
    # Add the text question
    current_content.append({"type": "text", "text": question})

    # 3. Append the current message to the history
    messages.append({"role": "user", "content": current_content})

    # 4. Prepare for the Model
    # apply_chat_template handles the multi-turn formatting automatically
    prompt = processor.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # We only pass the CURRENT image to the processor to save GPU memory (VRAM)
    # The history contains the text of previous turns
    inputs = processor(
        text=[prompt], 
        images=[img] if img else None, 
        return_tensors="pt"
    ).to(model.device)

    # 5. Generate Answer
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=128)

    # Decode only the new tokens
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, output_ids)
    ]

    answer = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    return {"answer": answer}
# 4. START TUNNEL AND SERVER
import asyncio

# Setup ngrok
nest_asyncio.apply()
public_url = ngrok.connect(8000)
print(f"\n🌍 API IS LIVE AT: {public_url.public_url}")
print("Use this URL in your application to make POST requests to /infer\n")

# Setup Uvicorn config manually
config = uvicorn.Config(app, host="0.0.0.0", port=8000, loop="asyncio")
server = uvicorn.Server(config)

# Run the server within the existing notebook loop
await server.serve()