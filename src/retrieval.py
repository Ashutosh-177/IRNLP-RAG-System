"""
Retrieval strategies: dense-only, BM25-only, and hybrid (dense + BM25 fused
via Reciprocal Rank Fusion). All three share the same chunk set so
tests/experiments/compare_retrieval_strategy.py can measure recall@k / MRR
per strategy on the same test queries.
"""

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.chunking import Chunk
from src.embeddings import Embedder
from src.vector_store import BruteForceVectorStore, ChromaVectorStore

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._corpus_tokens = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(self._corpus_tokens)

    def query(self, query_text: str, k: int = 10) -> list[RetrievedChunk]:
        scores = self._bm25.get_scores(_tokenize(query_text))
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i])) for i in ranked]


class Retriever:
    """
    strategy: "dense" | "bm25" | "hybrid"
    vector_store_cls: BruteForceVectorStore | ChromaVectorStore
    """

    def __init__(self, chunks: list[Chunk], embedder: Embedder, vector_store_cls=ChromaVectorStore,
                 rrf_k: int = 60):
        self.chunks = chunks
        self.embedder = embedder
        self.rrf_k = rrf_k

        embeddings = embedder.embed_documents([c.text for c in chunks])
        self.vector_store = vector_store_cls()
        self.vector_store.build(chunks, embeddings)
        self.bm25_index = BM25Index(chunks)

    def _dense(self, query: str, k: int) -> list[RetrievedChunk]:
        qvec = self.embedder.embed_query(query)
        return [RetrievedChunk(c, s) for c, s in self.vector_store.query(qvec, k)]

    def _bm25(self, query: str, k: int) -> list[RetrievedChunk]:
        return self.bm25_index.query(query, k)

    def _hybrid(self, query: str, k: int, pool: int = 20) -> list[RetrievedChunk]:
        dense = self._dense(query, pool)
        bm25 = self._bm25(query, pool)

        rrf_scores: dict[str, float] = {}
        chunk_by_id: dict[str, Chunk] = {}
        for ranked_list in (dense, bm25):
            for rank, item in enumerate(ranked_list):
                cid = item.chunk.chunk_id
                chunk_by_id[cid] = item.chunk
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self.rrf_k + rank + 1)

        ranked_ids = sorted(rrf_scores, key=lambda cid: -rrf_scores[cid])[:k]
        return [RetrievedChunk(chunk_by_id[cid], rrf_scores[cid]) for cid in ranked_ids]

    def retrieve(self, query: str, k: int = 5, strategy: str = "hybrid") -> list[RetrievedChunk]:
        if strategy == "dense":
            return self._dense(query, k)
        if strategy == "bm25":
            return self._bm25(query, k)
        if strategy == "hybrid":
            return self._hybrid(query, k)
        raise ValueError(f"unknown strategy: {strategy}")
