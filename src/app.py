"""FastAPI endpoint returning an answer with citations from the local RAG pipeline.

Run:
    uvicorn src.app:app --port 8000
"""
from __future__ import annotations

import requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .retrieve import REFUSAL, citations, generate, search

app = FastAPI(title="Private RAG (Ollama + Qdrant)", version="1.0.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    id: int
    source: str
    page: int
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    try:
        kwargs = {"top_k": req.top_k} if req.top_k else {}
        hits = search(req.question, **kwargs)
        if not hits:
            return AskResponse(answer=REFUSAL, citations=[], refused=True)
        answer = generate(req.question, hits)
    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"Local service unavailable: {exc.__class__.__name__}")
    except Exception as exc:  # e.g. Qdrant connection errors
        raise HTTPException(status_code=503, detail=f"Retrieval failed: {exc.__class__.__name__}")
    return AskResponse(answer=answer, citations=[Citation(**c) for c in citations(hits)], refused=False)
