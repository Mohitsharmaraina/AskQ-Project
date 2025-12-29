# # Install the core model requirements
# !pip install -q transformers accelerate peft bitsandbytes qwen-vl-utils

# # Install the server requirements
# !pip install -q fastapi uvicorn pyngrok nest_asyncio python-multipart
#!pip install -q redis sentence-transformers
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
from google.colab import userdata
from typing import Optional, List
import json
import hashlib
from sentence_transformers import SentenceTransformer
import redis
from redis.commands.search.field import VectorField, TextField, TagField
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query



# Retrieve your tokens securely
HF_TOKEN = userdata.get("HF_TOKEN")
NGROK_TOKEN = userdata.get("NGROK_TOKEN")
REDIS_HOST = userdata.get("REDIS_HOST") 
REDIS_PORT = userdata.get("REDIS_PORT")
REDIS_PASSWORD =userdata.get("REDIS_PASSWORD")

r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, password=REDIS_PASSWORD, decode_responses=True)
encoder = SentenceTransformer('all-MiniLM-L6-v2') # Lightweight for Colab

login(token=HF_TOKEN)
ngrok.set_auth_token(NGROK_TOKEN)

BASE_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
LORA_MODEL = "Mohit-02/qwen2-vl-2b-chartqa-lora"
OFFLOAD_DIR = "model_offload"
os.makedirs(OFFLOAD_DIR, exist_ok=True)

# 1. Define the index name
INDEX_NAME = "idx:cache"

try:
    # 2. Check if index already exists
    r.ft(INDEX_NAME).info()
    print(f"Index '{INDEX_NAME}' already exists. No need to recreate.")
except:
    # 3. Create the index if it doesn't exist
    print(f"Creating index '{INDEX_NAME}'...")
    
    schema = (
        # TagField for exact matching of the image hash
        TagField("img_hash"),
        # TextField for the actual question (optional, good for debugging)
        TextField("question"),
        # VectorField for the semantic search
        VectorField("vector", "FLAT", {
            "TYPE": "FLOAT32", 
            "DIM": 384,            # Must match SentenceTransformer('all-MiniLM-L6-v2')
            "DISTANCE_METRIC": "COSINE"
        })
    )
    
    # Define that we are indexing 'hashes' (standard Redis keys) starting with 'cache:'
    definition = IndexDefinition(prefix=["cache:"], index_type=IndexType.HASH)
    
    r.ft(INDEX_NAME).create_index(fields=schema, definition=definition)
    print(f" Index '{INDEX_NAME}' created successfully!")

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

def get_image_hash(img):
    """Creates a unique MD5 hash for the image pixels."""
    return hashlib.md5(img.tobytes()).hexdigest()

def check_semantic_cache(question, img_hash, threshold=0.15):
    """Searches Redis for a semantically similar question with the same image."""
    query_vector = encoder.encode(question).astype('float32').tobytes()
    
    # Hybrid search: Match the exact image hash AND find similar text
    # Note: This assumes you've set up a RediSearch index named 'idx:cache'
    base_query = f"@img_hash:{{{img_hash}}} => [KNN 1 @vector $vec AS score]"
    q = Query(base_query).sort_by("score").return_fields("answer", "score").dialect(2)
    
    results = r.ft("idx:cache").search(q, query_params={"vec": query_vector})
    
    if results.docs and float(results.docs[0].score) < threshold:
        return results.docs[0].answer
    return None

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
    img_hash = "no_image"
    
    if image:
        img = Image.open(image.file).convert("RGB")
        img_hash = get_image_hash(img)
        # Add image to the current content turn
        current_content.append({"type": "image", "image": img})
    
    # Add the text question
    current_content.append({"type": "text", "text": question})

    # 3. Append the current message to the history
    messages.append({"role": "user", "content": current_content})

    # --- SEMANTIC CACHE CHECK ---
    cached_answer = check_semantic_cache(question, img_hash)
    if cached_answer:
        print(" Cache Hit!")
        return {"answer": cached_answer, "source": "cache"}

    # --- ACTUAL INFERENCE (If Cache Miss) ---
    print(" Cache Miss. Running Model...")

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
    
    # --- STORE IN CACHE ---
    question_vector = encoder.encode(question).astype('float32').tobytes()
    cache_entry = {
        "vector": question_vector,
        "img_hash": img_hash,
        "question": question,
        "answer": answer
    }
    r.hset(f"cache:{hashlib.sha256(question.encode()).hexdigest()}", mapping=cache_entry)
    
    return {"answer": answer, "source": "model"}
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