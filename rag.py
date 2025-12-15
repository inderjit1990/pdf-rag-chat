from pathlib import Path
import uuid
import os # <--- NEW IMPORT

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama import ChatOllama


BASE_DIR = Path(__file__).parent
INDEX_ROOT = BASE_DIR / "indexes"  # all indexes live here
INDEX_ROOT.mkdir(exist_ok=True)

def build_vectorstore_for_pdf(pdf_path: Path, file_id: str) -> None:
    """
    One-time indexing for a given PDF.
    Creates a dedicated Chroma index directory for this file_id.
    """
    persist_dir = INDEX_ROOT / file_id
    persist_dir.mkdir(exist_ok=True, parents=True)

    loader = PyPDFLoader(str(pdf_path))
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=str(persist_dir),
    )


def load_vectorstore_for_file_id(file_id: str):
    """
    Load existing Chroma index for a given file_id.
    """
    persist_dir = INDEX_ROOT / file_id
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return Chroma(
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
    )


def create_file_id() -> str:
    return uuid.uuid4().hex


def query_pdf(question: str, file_id: str):
    """
    Query an already indexed PDF using its file_id, connecting to Ollama Cloud.
    """
    vectorstore = load_vectorstore_for_file_id(file_id)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)

    prompt = (
        "You are a helpful assistant. Use the context to answer the question.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )

    # --- START OF REQUIRED CHANGES ---
# 1. Define the Ollama Cloud API URL
    OLLAMA_CLOUD_URL = "https://ollama.com" 

    # 2. Retrieve the API Key - REMOVE THE os.environ.get() LINE ENTIRELY

    # 3. Prepare the Authorization header with the hardcoded key
    OLLAMA_KEY = "****************************"

    headers = {
        "Authorization": f"Bearer {OLLAMA_KEY}"
    }
    
    # 4. Remove the check that raises the ValueError
    # The check is not needed if you hardcode the key.

    # 5. Instantiate ChatOllama with the required parameters
    llm = ChatOllama(
        model="gpt-oss:120b", 
        base_url=OLLAMA_CLOUD_URL,
        client_kwargs={"headers": headers}
    )

    response = llm.invoke(prompt)

    return response.content
