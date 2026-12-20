"""Shared helpers: configuration, document loading, chunking and local embeddings."""
from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from typing import Iterator

import requests

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2")
COLLECTION = os.getenv("COLLECTION", "docs")
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.35"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1200"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Fixed namespace so re-ingesting the same chunk overwrites the same point (idempotent).
_NAMESPACE = uuid.UUID("6f1c2d3e-4b5a-4c6d-8e7f-901234567890")


def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks, preferring to break on whitespace."""
    if size <= 0:
        raise ValueError("size must be positive")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            # move the cut back to the last whitespace within the final 20% of the window
            window_start = max(start + int(size * 0.8), start + 1)
            cut = text.rfind(" ", window_start, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)
        # avoid starting in the middle of a word
        if start > 0 and text[start - 1] != " " and text[start] != " ":
            nxt = text.find(" ", start, min(start + overlap + 1, n))
            if nxt != -1:
                start = nxt + 1
    return chunks


def iter_documents(input_dir: str | Path) -> Iterator[tuple[str, int, str]]:
    """Yield (source_name, page_number, text) for every supported file in a directory."""
    root = Path(input_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        name = str(path.relative_to(root))
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader

            for page_no, page in enumerate(PdfReader(str(path)).pages, start=1):
                yield name, page_no, page.extract_text() or ""
        else:
            yield name, 1, path.read_text(encoding="utf-8", errors="replace")


def embed(text: str, timeout: int = 120) -> list[float]:
    """Embed text with a local Ollama embedding model."""
    r = requests.post(
        f"{OLLAMA_URL}/api/embed",
        json={"model": EMBED_MODEL, "input": text},
        timeout=timeout,
    )
    if r.status_code == 404:
        # Older Ollama versions only expose /api/embeddings
        r = requests.post(
            f"{OLLAMA_URL}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": text},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()["embedding"]
    r.raise_for_status()
    data = r.json()
    if "embeddings" in data:
        return data["embeddings"][0]
    return data["embedding"]


def point_id(source: str, page: int, index: int, text: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{source}|{page}|{index}|{text}"))
