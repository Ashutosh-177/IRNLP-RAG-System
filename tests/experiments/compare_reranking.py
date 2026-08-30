"""
Justifies the cross-encoder reranking step: retrieves a pool of 10 candidates
via hybrid retrieval, then compares "top 5 by fusion score" vs "top 5 after
cross-encoder rerank" on recall@5, MRR, and precision@1 (is the single best
result actually a gold doc?).

Usage: python tests/experiments/compare_reranking.py
"""

from src.chunking import chunk_corpus
from src.embeddings import Embedder
from src.reranker import Reranker
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore
from tests.experiments._common import load_articles, load_queries_with_gold, print_table, recall_at_k, reciprocal_rank

POOL = 10
K = 5


def precision_at_1(hits, gold_doc_ids) -> float:
    if not hits:
        return 0.0
    return 1.0 if hits[0].chunk.doc_id in set(gold_doc_ids) else 0.0


def main():
    articles = load_articles()
    queries = load_queries_with_gold()
    chunks = chunk_corpus(articles, strategy="sentence_aware")
    embedder = Embedder()
    retriever = Retriever(chunks, embedder, vector_store_cls=BruteForceVectorStore)
    reranker = Reranker()

    rows = []
    for label, use_rerank in (("no_rerank (fusion order)", False), ("with_cross_encoder_rerank", True)):
        recalls, rrs, p1s = [], [], []
        for q in queries:
            candidates = retriever.retrieve(q["query"], k=POOL, strategy="hybrid")
            hits = reranker.rerank(q["query"], candidates, top_k=K) if use_rerank else candidates[:K]
            recalls.append(recall_at_k(hits, q["gold_doc_ids"]))
            rrs.append(reciprocal_rank(hits, q["gold_doc_ids"]))
            p1s.append(precision_at_1(hits, q["gold_doc_ids"]))
        rows.append({
            "config": label,
            f"recall@{K}": round(sum(recalls) / len(recalls), 3),
            "MRR": round(sum(rrs) / len(rrs), 3),
            "precision@1": round(sum(p1s) / len(p1s), 3),
        })

    print(f"Pool size={POOL}, evaluated on {len(queries)} queries (final k={K})\n")
    print_table(rows, ["config", f"recall@{K}", "MRR", "precision@1"])


if __name__ == "__main__":
    main()
