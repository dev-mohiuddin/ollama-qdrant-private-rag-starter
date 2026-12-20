"""Offline tests: no Ollama or Qdrant required.

Run:  python -m unittest discover -s tests -v
"""
import unittest

from src.common import chunk_text, iter_documents, point_id
from src.ingest import collect_chunks
from src.retrieve import REFUSAL, Hit, build_prompt, citations, generate


class ChunkingTests(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n  "), [])

    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("hello world", size=100, overlap=10), ["hello world"])

    def test_chunks_cover_text_and_overlap(self):
        text = " ".join(f"word{i}" for i in range(400))
        chunks = chunk_text(text, size=300, overlap=60)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(len(c), 300)
            self.assertFalse(c.startswith("ord"))  # never starts mid-word
        joined = " ".join(chunks)
        for i in range(400):
            self.assertIn(f"word{i}", joined)
        # consecutive chunks share some text
        tail = chunks[0].split()[-1]
        self.assertIn(tail, chunks[1])

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_text("abc", size=10, overlap=10)


class IngestDryRunTests(unittest.TestCase):
    def test_sample_document_is_loaded(self):
        docs = list(iter_documents("data"))
        self.assertTrue(any(name == "sample_public_doc.md" for name, _, _ in docs))
        chunks = collect_chunks("data", size=400, overlap=50)
        self.assertGreater(len(chunks), 0)
        self.assertEqual({"text", "source", "page", "chunk_index"}, set(chunks[0]))

    def test_point_ids_are_stable(self):
        a = point_id("a.md", 1, 0, "text")
        self.assertEqual(a, point_id("a.md", 1, 0, "text"))
        self.assertNotEqual(a, point_id("a.md", 1, 1, "text"))


class RetrievalHelpersTests(unittest.TestCase):
    def test_refusal_without_hits(self):
        self.assertEqual(generate("anything", []), REFUSAL)

    def test_prompt_and_citations(self):
        hits = [Hit(text="RAG retrieves passages.", source="doc.md", page=2, score=0.812345)]
        prompt = build_prompt("What is RAG?", hits)
        self.assertIn("[1] (source: doc.md, page 2)", prompt)
        self.assertIn("Question: What is RAG?", prompt)
        self.assertEqual(citations(hits), [{"id": 1, "source": "doc.md", "page": 2, "score": 0.8123}])


class InMemoryQdrantTests(unittest.TestCase):
    """Exercises the real Qdrant client API against an in-memory Qdrant (no server needed)."""

    def test_upsert_and_query_points(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, PointStruct, VectorParams

        client = QdrantClient(":memory:")
        client.create_collection("docs", vectors_config=VectorParams(size=3, distance=Distance.COSINE))
        client.upsert(
            "docs",
            points=[
                PointStruct(id=point_id("a.md", 1, 0, "rag"), vector=[1.0, 0.0, 0.0],
                            payload={"text": "rag", "source": "a.md", "page": 1}),
                PointStruct(id=point_id("b.md", 1, 0, "other"), vector=[0.0, 1.0, 0.0],
                            payload={"text": "other", "source": "b.md", "page": 1}),
            ],
        )
        res = client.query_points(collection_name="docs", query=[0.9, 0.1, 0.0], limit=2,
                                  with_payload=True, score_threshold=0.35)
        self.assertEqual(res.points[0].payload["source"], "a.md")
        self.assertEqual(len(res.points), 1)  # the unrelated chunk is below the threshold
        # upserting the same deterministic id again does not duplicate
        client.upsert("docs", points=[PointStruct(id=point_id("a.md", 1, 0, "rag"), vector=[1.0, 0.0, 0.0],
                                                  payload={"text": "rag", "source": "a.md", "page": 1})])
        self.assertEqual(client.count("docs").count, 2)


if __name__ == "__main__":
    unittest.main()
