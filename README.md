# PDF RAG Chat with FastAPI and Ollama

Chat with your own PDF documents using a Retrieval-Augmented Generation (RAG) pipeline built with FastAPI, LangChain, Chroma, and Ollama Cloud.

This project lets you:
- Upload a PDF (e.g., CV, documentation, small reports).
- Index it into a local vector store (Chroma).
- Ask questions from a web UI and get AI answers grounded in your PDF content.

## Tech Stack

- Backend: FastAPI, LangChain, ChromaDB
- LLM: Ollama Cloud (`gpt-oss:120b` via `langchain-ollama`)
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface`
- Frontend: Static HTML + vanilla JavaScript

## Directory Structure


## Prerequisites

- Python 3.10+ recommended
- An [Ollama Cloud](https://ollama.com) account and API key
- `gpt-oss:120b` model available in Ollama Cloud

## Setup

1. Clone the repo:
2. Create and activate a virtual environment:
   python3 -m venv .venv
   source .venv/bin/activate

3. Install dependencies:
   mentions in req file.

4. Configure Ollama Cloud

In `app/rag.py`, ensure you have:
OLLAMA_CLOUD_URL = "https://ollama.com"
OLLAMA_KEY = "YOUR_REAL_OLLAMA_KEY_HERE"


Replace the placeholder key with your own key. **Do not commit your real key to a public repo.** Use environment variables in production.

## Run the Backend

From the `app` folder terminal:


uvicorn api:app --reload

This will start FastAPI on `http://127.0.0.1:8000`.

## Run the Frontend

Open `frontend/index.html` directly in your browser (double-click or `open frontend/index.html` on macOS).

The frontend expects the backend at:

- `POST http://127.0.0.1:8000/upload` – upload and index a PDF
- `POST http://127.0.0.1:8000/ask` – ask a question about that PDF

## Usage

1. Click **Choose File** and select a PDF.
2. Click **Upload PDF** and wait until status shows `Ready. file_id: ...`.
3. Type a question in the input box (e.g., "What is this document about?") and click **Send**.
4. The answer appears as a gray bot message. Click the 📋 icon to copy the answer.

## Notes & Limitations

- This is a demo / learning project; do not use it for sensitive financial or personal documents in production.
- Bank statements and highly tabular PDFs may require structured parsing instead of pure text RAG.
- For production, move the Ollama key to environment variables and tighten CORS settings.






