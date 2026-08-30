"""
Justifies the chunking strategy choice: fixed-size word windows vs
sentence-aware windows (never splits a sentence), holding embedding model and
retrieval strategy constant, measured by recall@5 and MRR on the labeled
test queries.

Usage: python tests/experiments/compare_chunking.py
"""

from src.chunking import chunk_corpus
from src.embeddings import Embedder
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore
from tests.experiments._common import load_articles, load_queries_with_gold, print_table, recall_at_k, reciprocal_rank

K = 5


def run_for_strategy(strategy: str, articles, embedder, queries) -> dict:
    chunks = chunk_corpus(articles, strategy=strategy)
    retriever = Retriever(chunks, embedder, vector_store_cls=BruteForceVectorStore)

    recalls, rrs = [], []
    for q in queries:
        hits = retriever.retrieve(q["query"], k=K, strategy="hybrid")
        recalls.append(recall_at_k(hits, q["gold_doc_ids"]))
        rrs.append(reciprocal_rank(hits, q["gold_doc_ids"]))

    return {
        "strategy": strategy, "num_chunks": len(chunks),
        "avg_chunk_words": round(sum(len(c.text.split()) for c in chunks) / len(chunks), 1),
        f"recall@{K}": round(sum(recalls) / len(recalls), 3),
        "MRR": round(sum(rrs) / len(rrs), 3),
    }


def main():
    articles = load_articles()
    queries = load_queries_with_gold()
    embedder = Embedder()

    rows = [
        run_for_strategy("fixed_size", articles, embedder, queries),
        run_for_strategy("sentence_aware", articles, embedder, queries),
    ]
    print(f"Evaluated on {len(queries)} queries with gold labels (k={K})\n")
    print_table(rows, ["strategy", "num_chunks", "avg_chunk_words", f"recall@{K}", "MRR"])


if __name__ == "__main__":
    main()
