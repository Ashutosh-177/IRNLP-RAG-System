"""
Justifies the embedding model choice: compares two local sentence-transformers
models on dense-only retrieval (isolating the embedding effect from BM25),
measured by recall@5 and MRR, plus embedding latency.

Usage: python tests/experiments/compare_embeddings.py
"""

import time

from src.chunking import chunk_corpus
from src.embeddings import ALT_MODEL, DEFAULT_MODEL, Embedder
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore
from tests.experiments._common import load_articles, load_queries_with_gold, print_table, recall_at_k, reciprocal_rank

K = 5


def run_for_model(model_name: str, articles, queries) -> dict:
    chunks = chunk_corpus(articles, strategy="sentence_aware")
    embedder = Embedder(model_name)

    t0 = time.time()
    retriever = Retriever(chunks, embedder, vector_store_cls=BruteForceVectorStore)
    index_time = time.time() - t0

    recalls, rrs = [], []
    t0 = time.time()
    for q in queries:
        hits = retriever.retrieve(q["query"], k=K, strategy="dense")
        recalls.append(recall_at_k(hits, q["gold_doc_ids"]))
        rrs.append(reciprocal_rank(hits, q["gold_doc_ids"]))
    query_time = (time.time() - t0) / len(queries)

    return {
        "model": model_name, "index_time_sec": round(index_time, 2),
        "avg_query_ms": round(query_time * 1000, 1),
        f"recall@{K}": round(sum(recalls) / len(recalls), 3),
        "MRR": round(sum(rrs) / len(rrs), 3),
    }


def main():
    articles = load_articles()
    queries = load_queries_with_gold()

    rows = [run_for_model(DEFAULT_MODEL, articles, queries), run_for_model(ALT_MODEL, articles, queries)]
    print(f"Dense-only retrieval, evaluated on {len(queries)} queries (k={K})\n")
    print_table(rows, ["model", "index_time_sec", "avg_query_ms", f"recall@{K}", "MRR"])


if __name__ == "__main__":
    main()
