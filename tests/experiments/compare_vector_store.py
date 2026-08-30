"""
Justifies the Chroma vector DB choice over a brute-force numpy baseline:
same chunks/embeddings, compares query latency and confirms recall parity
(at this corpus size a flat index and Chroma's ANN index should retrieve the
same results; the point is to show Chroma adds persistence/indexing
structure for negligible latency cost, which is what justifies it for the
production-scale redesign later, not raw speed at this small scale).

Usage: python tests/experiments/compare_vector_store.py
"""

import time

from src.chunking import chunk_corpus
from src.embeddings import Embedder
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore, ChromaVectorStore
from tests.experiments._common import load_articles, load_queries_with_gold, print_table, recall_at_k, reciprocal_rank

K = 5


def run_for_store(store_cls, articles, embedder, queries) -> dict:
    chunks = chunk_corpus(articles, strategy="sentence_aware")

    t0 = time.time()
    retriever = Retriever(chunks, embedder, vector_store_cls=store_cls)
    build_time = time.time() - t0

    recalls, rrs = [], []
    t0 = time.time()
    for q in queries:
        hits = retriever.retrieve(q["query"], k=K, strategy="dense")
        recalls.append(recall_at_k(hits, q["gold_doc_ids"]))
        rrs.append(reciprocal_rank(hits, q["gold_doc_ids"]))
    avg_query_ms = (time.time() - t0) / len(queries) * 1000

    return {
        "store": store_cls.__name__, "build_time_sec": round(build_time, 2),
        "avg_query_ms": round(avg_query_ms, 2),
        f"recall@{K}": round(sum(recalls) / len(recalls), 3),
        "MRR": round(sum(rrs) / len(rrs), 3),
    }


def main():
    articles = load_articles()
    queries = load_queries_with_gold()
    embedder = Embedder()

    rows = [
        run_for_store(BruteForceVectorStore, articles, embedder, queries),
        run_for_store(ChromaVectorStore, articles, embedder, queries),
    ]
    print(f"Dense retrieval, evaluated on {len(queries)} queries (k={K})\n")
    print_table(rows, ["store", "build_time_sec", "avg_query_ms", f"recall@{K}", "MRR"])
    print("\nNote: at this corpus size (a few hundred chunks) both are effectively exact "
          "cosine search; Chroma's value is persistence, metadata filtering, and an ANN "
          "index (HNSW) that stays sub-linear as the corpus grows -- see production redesign.")


if __name__ == "__main__":
    main()
