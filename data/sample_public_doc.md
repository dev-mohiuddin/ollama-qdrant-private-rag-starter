# Sample document (public, written for this repository)

This short sample document exists so you can test ingestion and retrieval without
using any private files. Replace it with your own public or internal documents.

## What is Retrieval-Augmented Generation?

Retrieval-Augmented Generation (RAG) is a technique where a Large Language Model (LLM)
answers a question using passages retrieved from a document collection. The retriever
finds the most relevant chunks, and the model writes an answer grounded in those chunks.

## Why run RAG locally?

Running the embedding model, the vector database and the LLM on your own machine or
server keeps documents inside your infrastructure. This is useful for organizations
that cannot send internal documents to external AI services.

## Components in this starter

- Ollama serves the local embedding model and the local chat model.
- Qdrant stores chunk embeddings together with metadata such as the source file and page.
- FastAPI exposes a /ask endpoint that returns an answer with citations.

## Chunking

Documents are split into overlapping chunks. Overlap helps keep sentences that cross a
chunk boundary retrievable. A common starting point is a chunk size of about 500 to 800
tokens with 10 to 15 percent overlap.
