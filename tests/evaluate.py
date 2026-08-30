"""
Runs the full labeled test set end-to-end through the live System (agent +
RAG + verification) and reports per-category and overall metrics:

- action_accuracy: did the agent choose the right terminal action
  (answer / ask_clarification / refuse)?
- for "answer" queries: doc_recall (did retrieval surface at least one gold
  doc?) and answer_correct (does the answer contain an expected substring?)
- verification_pass_rate: how often the grounding check passed

Usage: python tests/evaluate.py [--no-verify] [--no-rerank] [--strategy hybrid]
Writes tests/results.json with per-query detail for the failure analysis.
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.system import System

TEST_QUERIES_PATH = Path(__file__).resolve().parent / "test_queries.json"
RESULTS_PATH = Path(__file__).resolve().parent / "results.json"


def evaluate(system: System, queries: list[dict]) -> dict:
    per_query = []
    for q in queries:
        t0 = time.time()
        response = system.ask(q["query"])
        elapsed = time.time() - t0

        action_correct = response.final_action == q["expected_action"]
        doc_recall = None
        answer_correct = None
        if q["expected_action"] == "answer":
            gold = set(q["gold_doc_ids"])
            doc_recall = bool(gold & set(response.citations)) if gold else None
            if q["expected_answer_contains"]:
                low = response.answer.lower()
                answer_correct = any(s.lower() in low for s in q["expected_answer_contains"])

        per_query.append({
            "id": q["id"], "category": q["category"], "query": q["query"],
            "expected_action": q["expected_action"], "actual_action": response.final_action,
            "action_correct": action_correct, "doc_recall": doc_recall, "answer_correct": answer_correct,
            "answer": response.answer, "citations": response.citations,
            "verification_passed": response.verification.passed if response.verification else None,
            "num_steps": len(response.agent_result.steps) if response.agent_result else 0,
            "elapsed_sec": round(elapsed, 2),
        })
        status = "OK" if action_correct and (answer_correct in (None, True)) else "FAIL"
        print(f"[{status}] {q['id']:4s} ({q['category']:18s}) action={response.final_action:18s} "
              f"expected={q['expected_action']:18s} {elapsed:.1f}s")

    return summarize(per_query)


def summarize(per_query: list[dict]) -> dict:
    by_cat = defaultdict(list)
    for r in per_query:
        by_cat[r["category"]].append(r)

    summary = {}
    for cat, rows in by_cat.items():
        n = len(rows)
        action_acc = sum(r["action_correct"] for r in rows) / n
        answerable = [r for r in rows if r["expected_action"] == "answer"]
        doc_recall = (sum(bool(r["doc_recall"]) for r in answerable) / len(answerable)) if answerable else None
        answer_acc = (sum(bool(r["answer_correct"]) for r in answerable) / len(answerable)) if answerable else None
        summary[cat] = {
            "n": n, "action_accuracy": round(action_acc, 3),
            "doc_recall": round(doc_recall, 3) if doc_recall is not None else None,
            "answer_accuracy": round(answer_acc, 3) if answer_acc is not None else None,
        }

    n = len(per_query)
    overall_action_acc = sum(r["action_correct"] for r in per_query) / n
    verified = [r for r in per_query if r["verification_passed"] is not None]
    verification_pass_rate = (sum(r["verification_passed"] for r in verified) / len(verified)) if verified else None

    return {"per_category": summary, "overall_action_accuracy": round(overall_action_acc, 3),
            "verification_pass_rate": round(verification_pass_rate, 3) if verification_pass_rate is not None else None,
            "per_query": per_query}


def print_summary(summary: dict):
    print("\n=== Summary ===")
    print(f"{'category':18s} {'n':>3s} {'action_acc':>11s} {'doc_recall':>11s} {'answer_acc':>11s}")
    for cat, s in summary["per_category"].items():
        print(f"{cat:18s} {s['n']:>3d} {s['action_accuracy']:>11.3f} "
              f"{str(s['doc_recall']):>11s} {str(s['answer_accuracy']):>11s}")
    print(f"\noverall action accuracy: {summary['overall_action_accuracy']:.3f}")
    print(f"verification pass rate: {summary['verification_pass_rate']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--llm", default="llama3.2:3b")
    args = parser.parse_args()

    queries = json.loads(TEST_QUERIES_PATH.read_text(encoding="utf-8"))
    system = System(llm_model=args.llm, use_reranker=not args.no_rerank, run_verification=not args.no_verify)

    summary = evaluate(system, queries)
    print_summary(summary)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nFull results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
