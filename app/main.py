from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import List, Dict, Any

from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

import chromadb
from chromadb.config import Settings

from pypdf import PdfReader
import tiktoken
from openai import OpenAI



load_dotenv()


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise RuntimeError("Missing OPENAI_API_KEY. Put it in .env as OPENAI_API_KEY=...")

client = OpenAI(api_key=OPENAI_API_KEY)

BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "data" / "uploads"
CHROMA_DIR = BASE_DIR / "data" / "chroma"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="RAG Doc Assistant", version="0.1.0")

chroma_client = chromadb.PersistentClient(
    path=str(CHROMA_DIR),
    settings=Settings(anonymized_telemetry=False),
)

collection = chroma_client.get_or_create_collection(name="docs")

class AskRequest(BaseModel):
    question: str
    top_k: int = 5



def read_file_text(file_path: Path) -> str:
    suffix = file_path.suffix.lower()


    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        pages = []
        for p in reader.pages:
            pages.append((p.extract_text() or "").strip())
        return "\n".join(pages)
    

    if suffix in [".txt", ".md"]:
        return file_path.read_text(encoding="utf-8", errors="ignore")
    
    raise HTTPException(status_code=400, detail="Unsupported file type. Use PDF, TXT, or MD.")

MAX_CHARS = 400_000
MAX_CHUNKS = 300

def chunk_text(text: str, max_tokens: int = 450, overlap_tokens: int = 80) -> List[str]:
    # Safety: limit huge documents to avoid MemoryError
    text = text[:MAX_CHARS]

    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    chunks: List[str] = []
    start = 0

    while start < len(tokens) and len(chunks) < MAX_CHUNKS:
        end = min(start + max_tokens, len(tokens))
        chunk = enc.decode(tokens[start:end]).strip()
        if chunk:
            chunks.append(chunk)

        start = end - overlap_tokens
        if start < 0:
            start = 0
        if start >= len(tokens):
            break

    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=texts,
    )
    return [d.embedding for d in resp.data]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}



@app.post("/upload")
async def upload(file: UploadFile = File(...)) -> Dict[str, Any]:
    ext = Path(file.filename).suffix.lower()
    if ext not in [".pdf", ".txt", ".md"]:
        raise HTTPException(status_code=400, detail="Only PDF, TXT, MD are allowed.")
    

    doc_id = str(uuid.uuid4())
    file_path = UPLOAD_DIR / f"{doc_id}{ext}"

    content = await file.read()
    file_path.write_bytes(content)

    text = read_file_text(file_path)
    if not text.strip():
        raise HTTPException(status_code=400, detail="Could not extract text from file.")
    
    chunks = chunk_text(text)
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunkable text found in file.")


    ids = []
    metadatas = []
    for i, ch in enumerate(chunks):
        ids.append(f"{doc_id}_{i}")
        metadatas.append({"doc_id": doc_id, "filename": file.filename, "chunk_index": i})

    embeddings = embed_texts(chunks[:100])
    chunks = chunks[:100]
    ids = ids[:100]
    metadatas = metadatas[:100]


    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,

    )

    return  {"doc_id": doc_id, "filename": file.filename, "chunks_indexed": len(chunks)}

@app.post("/ask")
def ask(body: AskRequest) -> Dict[str, Any]:
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question is required.")
    
    q_embed = embed_texts([body.question])[0]

    results = collection.query(
        query_embeddings=[q_embed],
        n_results=max(1, min(body.top_k, 10)),
        include=["documents", "metadatas"],

    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    if not docs:
        return {"answer": "No documents indexed yet. Upload a file first.", "citations": []}
    
    context_blocks = []
    citations = []

    for i, (d, m) in enumerate(zip(docs, metas), start=1):
        context_blocks.append(f"[{i}] {d}")
        citations.append(
            {
                "n": i,
                "filename": m.get("filename"),
                "doc_id": m.get("doc_id"),
                "chunk_index": m.get("chunk_index"),
            }
        )

    prompt = (
        "Answer using ONLY the context below. "
        "If the answer is not in the context, say you do not know.\n\n"
        "CONTEXT:\n"
        + "\n\n".join(context_blocks)
        + "\n\nQUESTION:\n"
        + body.question
        + "\n\nReturn a short answer and include citation numbers like [1], [2]."
    )

    chat = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )

    return {
        "answer": chat.choices[0].message.content,
        "citations": citations,
    }
