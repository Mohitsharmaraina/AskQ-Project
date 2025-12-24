# AskQ: Multi-Modal Chat Assistant 🤖

**AskQ** is a multi-modal AI assistant powered by a fine-tuned **Qwen2-VL-2B** model. It can "see" images, understand charts, and maintain a conversation history.

## 🏗️ Architecture

- **Fine-Tuning:** Trained on Google Colab using LoRA with ChartQA dataset.
- **Dataset-Link:** [Hugging Face ChartQA dataset.](https://huggingface.co/datasets/HuggingFaceM4/ChartQA)
- **Model Hosting:** [Mohit-02/qwen2-vl-2b-chartqa-lora](https://huggingface.co/Mohit-02/qwen2-vl-2b-chartqa-lora)
- **Backend:** FastAPI hosted on Kaggle using Ngrok for tunneling.
- **Frontend:** Streamlit web interface running locally.

## 🚀 Getting Started

### 1. Prerequisites

- Python 3.9+
- A Hugging Face Write Token
- An Ngrok Auth Token

### 2. Backend Setup (Kaggle)

1. Upload the `backend/main_api.py` code to a Kaggle Notebook.
2. Add your `HF_TOKEN` and `NGROK_TOKEN` to Kaggle Secrets.
3. Run the notebook to get your **Public Ngrok URL**.

### 3. Frontend Setup (Local)

1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the Streamkut app using command.
   streamlit run frontend/app.py

4. Enter your Ngrok URL in the sidebar and set number of messages as context for model.
5. Enter text prompts or text and image prompts and then start chatting!

### 4. Screenshots

![Frontend UI](<Screenshot (25).png>)
