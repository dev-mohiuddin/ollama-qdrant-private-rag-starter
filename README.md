# Private RAG Starter — Ollama + Qdrant + Docker

A minimal, fully self-hosted Retrieval-Augmented Generation (RAG) starter. Documents, embeddings and the Large Language Model (LLM) all run on your own machine or server — no external AI API calls and no API keys.

## Architecture

```
Documents (.pdf / .txt / .md)
   → chunking (overlapping chunks)
   → local embeddings (Ollama, e.g. nomic-embed-text)
   → Qdrant (vectors + metadata: source file, page)
   → top-k retrieval
   → local LLM (Ollama, e.g. llama3.2)
   → answer with citations
```

## What's inside

| Path | Purpose |
|---|---|
| `docker-compose.yml` | Starts Ollama and Qdrant locally |
| `src/common.py` | Configuration, document loading, overlapping chunking, local embeddings |
| `src/ingest.py` | Parse, chunk, embed and store documents in Qdrant (supports `--dry-run`) |
| `src/retrieve.py` | Top-k retrieval with metadata and local answer generation (CLI) |
| `src/app.py` | FastAPI `POST /ask` endpoint returning an answer with citations |
| `data/sample_public_doc.md` | Small public sample document for testing |
| `tests/test_rag.py` | Offline unit tests (no Ollama or Qdrant needed) |
| `.env.example` | Configuration defaults |

## Quick start

```bash
git clone https://github.com/dev-mohiuddin/ollama-qdrant-private-rag-starter
cd ollama-qdrant-private-rag-starter
cp .env.example .env

# 1. Start local services
docker compose up -d
docker exec -it ollama ollama pull nomic-embed-text
docker exec -it ollama ollama pull llama3.2

# 2. Install Python dependencies (Python 3.10+)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 3. Put your documents in data/ (.pdf, .txt, .md) and index them
python -m src.ingest --input data/ --dry-run   # optional: check parsing and chunking first
python -m src.ingest --input data/

# 4a. Ask from the command line
python -m src.retrieve "What is Retrieval-Augmented Generation?" --answer

# 4b. Or run the API
uvicorn src.app:app --port 8000
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "Why run RAG locally?"}'
```

Example response:

```json
{
  "answer": "Running the embedding model, vector database and LLM locally keeps documents inside your infrastructure [1].",
  "citations": [{"id": 1, "source": "sample_public_doc.md", "page": 1, "score": 0.78}],
  "refused": false
}
```

(The score above is illustrative; your values depend on the documents and embedding model.)

## Run the offline tests

```bash
python -m unittest discover -s tests -v
```

## Design choices

- **Local embeddings** so document text never leaves your infrastructure
- **Metadata stored with each chunk** (source file, page) so answers can cite sources
- **Refusal when nothing relevant is retrieved** (score below `MIN_SCORE`), to reduce invented answers
- **Deterministic point IDs**, so re-indexing the same documents updates rather than duplicates chunks
- **Docker Compose** for reproducible setup

## Tuning tips

- Start with chunk size ~500–800 tokens (roughly 2,000–3,200 characters) and overlap ~10–15%
- Compare `TOP_K` = 3, 5, 8 on a small set of real questions
- Adjust `MIN_SCORE` if relevant passages are refused or irrelevant ones slip through
- Add hybrid (keyword + vector) search if exact terms, codes or names matter

## License

[MIT](LICENSE)

---

Need a custom private RAG system or local LLM fine-tuning and deployment? You can order through my Fiverr gig:
[Private RAG and local LLM deployment](https://www.fiverr.com/mern_mohiuddin/build-a-private-rag-and-fine-tune-an-llm-for-local-deployment) · [Fiverr profile](https://www.fiverr.com/mern_mohiuddin)
