"""
Two interchangeable vector store backends over the same (chunk, embedding)
data, so tests/experiments/compare_vector_store.py can measure Chroma against
a brute-force numpy baseline (latency, recall@k) to justify the Chroma choice
rather than just asserting it.

Both expose the same interface: build(chunks, embeddings) / query(query_vec, k).
"""

import shutil
import uuid
from pathlib import Path

import numpy as np

from src.chunking import Chunk

PERSIST_DIR = Path(__file__).resolve().parent.parent / "data" / "chroma_store"


class BruteForceVectorStore:
    """Flat numpy cosine-similarity search. No index structure, no persistence."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunks: list[Chunk], embeddings: np.ndarray):
        self.chunks = chunks
        self.matrix = embeddings  # assumed L2-normalized already

    def query(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        scores = self.matrix @ query_vec
        top_idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in top_idx]


class ChromaVectorStore:
    """Persistent Chroma collection. Embeddings are supplied externally
    (we control the embedding model), Chroma just indexes + stores + persists."""

    def __init__(self, collection_name: str = "rag_corpus", persist: bool = True):
        import chromadb
        if persist:
            self._client = chromadb.PersistentClient(path=str(PERSIST_DIR))
        else:
            self._client = chromadb.EphemeralClient()
        try:
            self._client.delete_collection(collection_name)
        except Exception:
            pass
        self.collection = self._client.create_collection(collection_name, metadata={"hnsw:space": "cosine"})
        self._chunk_by_id: dict[str, Chunk] = {}

    def build(self, chunks: list[Chunk], embeddings: np.ndarray):
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "doc_title": c.doc_title, "cluster": c.cluster, "url": c.url} for c in chunks],
        )

    def query(self, query_vec: np.ndarray, k: int = 5) -> list[tuple[Chunk, float]]:
        result = self.collection.query(query_embeddings=[query_vec.tolist()], n_results=k)
        out = []
        for chunk_id, distance in zip(result["ids"][0], result["distances"][0]):
            similarity = 1 - distance  # cosine space: distance = 1 - cosine_sim
            out.append((self._chunk_by_id[chunk_id], similarity))
        return out


def fresh_persist_dir():
    """Wipes any existing persisted Chroma store, for a clean rebuild."""
    if PERSIST_DIR.exists():
        shutil.rmtree(PERSIST_DIR)
