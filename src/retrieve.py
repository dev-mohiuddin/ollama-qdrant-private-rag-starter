"""Top-k retrieval from Qdrant with source metadata, plus local answer generation.

Usage:
    python -m src.retrieve "What is RAG?"              # print retrieved chunks
    python -m src.retrieve "What is RAG?" --answer     # also generate an answer with Ollama
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import requests

from .common import COLLECTION, LLM_MODEL, MIN_SCORE, OLLAMA_URL, QDRANT_URL, TOP_K, embed

REFUSAL = "I could not find relevant information in the indexed documents to answer this question."

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "Cite passages inline like [1] or [2]. If the context does not contain the answer, "
    "say that you could not find it in the documents. Do not use outside knowledge."
)


@dataclass
class Hit:
    text: str
    source: str
    page: int
    score: float


def search(question: str, top_k: int = TOP_K, min_score: float = MIN_SCORE, collection: str = COLLECTION) -> list[Hit]:
    from qdrant_client import QdrantClient

    vector = embed(question)
    client = QdrantClient(url=QDRANT_URL)
    result = client.query_points(
        collection_name=collection,
        query=vector,
        limit=top_k,
        with_payload=True,
        score_threshold=min_score,
    )
    hits = []
    for p in result.points:
        payload = p.payload or {}
        hits.append(
            Hit(
                text=payload.get("text", ""),
                source=payload.get("source", "unknown"),
                page=int(payload.get("page", 1)),
                score=float(p.score),
            )
        )
    return hits


def build_prompt(question: str, hits: list[Hit]) -> str:
    context = "\n\n".join(f"[{i}] (source: {h.source}, page {h.page})\n{h.text}" for i, h in enumerate(hits, start=1))
    return f"Context passages:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def generate(question: str, hits: list[Hit], timeout: int = 300) -> str:
    if not hits:
        return REFUSAL
    r = requests.post(
        f"{OLLAMA_URL}/api/chat",
        json={
            "model": LLM_MODEL,
            "stream": False,
            "options": {"temperature": 0.1},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        },
        timeout=timeout,
    )
    r.raise_for_status()
    return r.json()["message"]["content"].strip()


def citations(hits: list[Hit]) -> list[dict]:
    return [
        {"id": i, "source": h.source, "page": h.page, "score": round(h.score, 4)}
        for i, h in enumerate(hits, start=1)
    ]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--answer", action="store_true", help="generate an answer with the local LLM")
    args = ap.parse_args(argv)

    try:
        hits = search(args.question, top_k=args.top_k, min_score=args.min_score)
    except Exception as exc:
        print(f"ERROR: retrieval failed ({exc.__class__.__name__}). "
              "Check that Ollama and Qdrant are running (docker compose up -d) and that documents are indexed.",
              file=sys.stderr)
        return 2
    if not hits:
        print(REFUSAL)
        return 0
    for c in citations(hits):
        print(f"[{c['id']}] {c['source']} p.{c['page']} (score {c['score']})")
    if args.answer:
        try:
            print("\n" + generate(args.question, hits))
        except requests.RequestException as exc:
            print(f"ERROR: answer generation failed ({exc.__class__.__name__}). Is Ollama running and the LLM pulled?",
                  file=sys.stderr)
            return 2
    else:
        for i, h in enumerate(hits, start=1):
            print(f"\n[{i}] {h.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
