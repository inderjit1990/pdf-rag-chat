from pathlib import Path
import shutil

from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag import (
    build_vectorstore_for_pdf,
    query_pdf,
    create_file_id,
    INDEX_ROOT,
)


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # dev only
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Question(BaseModel):
    file_id: str
    question: str


UPLOAD_DIR = Path(__file__).parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    # 1) Save uploaded PDF
    file_id = create_file_id()
    dest_path = UPLOAD_DIR / f"{file_id}.pdf"

    with dest_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    # 2) Build index for this PDF
    build_vectorstore_for_pdf(dest_path, file_id)

    # 3) Return file_id to use for questions
    return {"file_id": file_id, "filename": file.filename}


@app.post("/ask")
async def ask_question(payload: Question):
    answer = query_pdf(payload.question, payload.file_id)
    return {"answer": answer}
