"""Shared helpers for the experiments/compare_*.py ablation scripts."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.retrieval import RetrievedChunk

CORPUS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "corpus" / "articles.json"
TEST_QUERIES_PATH = Path(__file__).resolve().parent.parent / "test_queries.json"


def load_articles() -> list[dict]:
    return json.loads(CORPUS_PATH.read_text(encoding="utf-8"))


def load_queries_with_gold() -> list[dict]:
    """Only queries that have gold_doc_ids are meaningful for retrieval metrics
    (ambiguous/insufficient_info queries deliberately have none)."""
    queries = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))
    return [q for q in queries if q["gold_doc_ids"]]


def recall_at_k(retrieved: list[RetrievedChunk], gold_doc_ids: list[str]) -> float:
    """Fraction of gold docs that appear among the retrieved chunks' doc_ids."""
    gold = set(gold_doc_ids)
    hit_docs = {r.chunk.doc_id for r in retrieved}
    return len(gold & hit_docs) / len(gold)


def reciprocal_rank(retrieved: list[RetrievedChunk], gold_doc_ids: list[str]) -> float:
    gold = set(gold_doc_ids)
    for rank, r in enumerate(retrieved, start=1):
        if r.chunk.doc_id in gold:
            return 1.0 / rank
    return 0.0


def print_table(rows: list[dict], columns: list[str]):
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    header = " | ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("-" * len(header))
    for r in rows:
        print(" | ".join(str(r.get(c, "")).ljust(widths[c]) for c in columns))
