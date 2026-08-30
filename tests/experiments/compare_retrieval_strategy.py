"""
Justifies the retrieval strategy choice: dense-only vs BM25-only vs hybrid
(Reciprocal Rank Fusion of both), same chunks and embedding model, measured
by recall@5 and MRR.

Usage: python tests/experiments/compare_retrieval_strategy.py
"""

from src.chunking import chunk_corpus
from src.embeddings import Embedder
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore
from tests.experiments._common import load_articles, load_queries_with_gold, print_table, recall_at_k, reciprocal_rank

K = 5


def main():
    articles = load_articles()
    queries = load_queries_with_gold()
    chunks = chunk_corpus(articles, strategy="sentence_aware")
    embedder = Embedder()
    retriever = Retriever(chunks, embedder, vector_store_cls=BruteForceVectorStore)

    rows = []
    for strategy in ("dense", "bm25", "hybrid"):
        recalls, rrs = [], []
        for q in queries:
            hits = retriever.retrieve(q["query"], k=K, strategy=strategy)
            recalls.append(recall_at_k(hits, q["gold_doc_ids"]))
            rrs.append(reciprocal_rank(hits, q["gold_doc_ids"]))
        rows.append({
            "strategy": strategy,
            f"recall@{K}": round(sum(recalls) / len(recalls), 3),
            "MRR": round(sum(rrs) / len(rrs), 3),
        })

    print(f"Evaluated on {len(queries)} queries with gold labels (k={K})\n")
    print_table(rows, ["strategy", f"recall@{K}", "MRR"])


if __name__ == "__main__":
    main()
