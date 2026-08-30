"""
Justifies the LLM choice: llama3.2:3b vs qwen2.5:3b-instruct, same retrieval
(so only generation quality differs), on direct_retrieval + multi_hop queries
(pure context->answer tasks, no tool use, so it isolates generation quality).
Measures answer accuracy (gold substring match) and average latency.

Usage: python tests/experiments/compare_llms.py
"""

import json
import time

from src.chunking import chunk_corpus
from src.embeddings import Embedder
from src.rag_pipeline import RagPipeline
from src.reranker import Reranker
from src.retrieval import Retriever
from src.vector_store import BruteForceVectorStore
from tests.experiments._common import CORPUS_PATH, TEST_QUERIES_PATH, load_articles, print_table

MODELS = ["llama3.2:3b", "qwen2.5:3b-instruct"]


def load_generation_queries() -> list[dict]:
    queries = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))
    return [q for q in queries if q["category"] in ("direct_retrieval", "multi_hop")]


def run_for_model(model: str, retriever, reranker, queries) -> dict:
    pipeline = RagPipeline(retriever, reranker=reranker, llm_model=model)
    correct = 0
    total_latency = 0.0
    for q in queries:
        t0 = time.time()
        result = pipeline.answer(q["query"])
        total_latency += time.time() - t0
        low = result.answer.lower()
        if any(s.lower() in low for s in q["expected_answer_contains"]):
            correct += 1
    return {
        "model": model,
        "answer_accuracy": round(correct / len(queries), 3),
        "avg_latency_sec": round(total_latency / len(queries), 2),
    }


def main():
    articles = load_articles()
    queries = load_generation_queries()
    chunks = chunk_corpus(articles, strategy="sentence_aware")
    embedder = Embedder()
    retriever = Retriever(chunks, embedder, vector_store_cls=BruteForceVectorStore)
    reranker = Reranker()

    rows = [run_for_model(m, retriever, reranker, queries) for m in MODELS]
    print(f"Evaluated on {len(queries)} direct_retrieval + multi_hop queries\n")
    print_table(rows, ["model", "answer_accuracy", "avg_latency_sec"])


if __name__ == "__main__":
    main()
