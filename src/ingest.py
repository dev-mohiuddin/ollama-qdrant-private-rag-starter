"""Parse documents, split into overlapping chunks, embed locally, store in Qdrant.

Usage:
    python -m src.ingest --input data/              # embed with Ollama and store in Qdrant
    python -m src.ingest --input data/ --dry-run    # only parse + chunk, no services needed
    python -m src.ingest --input data/ --recreate   # drop and rebuild the collection
"""
from __future__ import annotations

import argparse
import sys

import requests

from .common import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION,
    chunk_text,
    embed,
    iter_documents,
    point_id,
)


def collect_chunks(input_dir: str, size: int, overlap: int) -> list[dict]:
    chunks: list[dict] = []
    for source, page, text in iter_documents(input_dir):
        for i, c in enumerate(chunk_text(text, size=size, overlap=overlap)):
            chunks.append({"text": c, "source": source, "page": page, "chunk_index": i})
    return chunks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/", help="directory with .pdf, .txt or .md files")
    ap.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    ap.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    ap.add_argument("--collection", default=COLLECTION)
    ap.add_argument("--recreate", action="store_true", help="delete the collection before indexing")
    ap.add_argument("--dry-run", action="store_true", help="parse and chunk only; do not call Ollama or Qdrant")
    args = ap.parse_args(argv)

    chunks = collect_chunks(args.input, args.chunk_size, args.overlap)
    files = sorted({c["source"] for c in chunks})
    print(f"Parsed {len(files)} file(s) into {len(chunks)} chunk(s)")

    if args.dry_run:
        for c in chunks[:3]:
            preview = c["text"][:80].replace("\n", " ")
            print(f"  [{c['source']} p.{c['page']} #{c['chunk_index']}] {preview}...")
        print("Dry run: nothing was embedded or stored.")
        return 0

    if not chunks:
        print("Nothing to index.")
        return 0

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams

    from .common import QDRANT_URL

    try:
        vectors = [embed(c["text"]) for c in _progress(chunks)]
    except requests.RequestException as exc:
        print(f"ERROR: could not get embeddings from Ollama ({exc.__class__.__name__}). "
              "Is Ollama running and is the embedding model pulled?", file=sys.stderr)
        return 2

    points = [
        PointStruct(
            id=point_id(c["source"], c["page"], c["chunk_index"], c["text"]),
            vector=v,
            payload=c,
        )
        for c, v in zip(chunks, vectors)
    ]
    try:
        client = QdrantClient(url=QDRANT_URL)
        if args.recreate and client.collection_exists(args.collection):
            client.delete_collection(args.collection)
        if not client.collection_exists(args.collection):
            client.create_collection(
                args.collection,
                vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE),
            )
        client.upsert(args.collection, points=points)
    except Exception as exc:
        print(f"ERROR: could not write to Qdrant at {QDRANT_URL} ({exc.__class__.__name__}). "
              "Is Qdrant running? Try: docker compose up -d", file=sys.stderr)
        return 2
    print(f"Indexed {len(points)} chunks into '{args.collection}'")
    return 0


def _progress(chunks: list[dict]):
    total = len(chunks)
    for n, c in enumerate(chunks, start=1):
        yield c
        if n % 25 == 0 or n == total:
            print(f"  embedded {n}/{total}")


if __name__ == "__main__":
    sys.exit(main())
