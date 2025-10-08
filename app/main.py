# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional
from rag.graph import chat  # uses session-aware chat with history + hop limit

app = FastAPI(title="Agentic RAG Chat")

class AskRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"  # allow multiple conversations

@app.get("/health")
def health():
    return {"ok": True}

@app.post("/ask")
def ask(req: AskRequest):
    answer = chat(req.question, session_id=req.session_id)
    return {"answer": answer, "session_id": req.session_id}
