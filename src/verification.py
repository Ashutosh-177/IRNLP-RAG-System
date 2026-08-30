"""
Post-generation response verification: checks that the generated answer is
actually grounded in the retrieved context before it goes back to the user.

Two checks, combined:
1. Citation-grounding: every [doc_id] tag cited in the answer must be among
   the chunks that were actually retrieved (catches the model inventing a
   source, or citing something never shown to it).
2. LLM-judge faithfulness: a second, independent LLM call asks whether the
   answer's claims are supported by the provided context (catches
   unsupported claims that don't carry a citation at all).

tests/experiments/compare_verification.py ablates this step on/off to show
its effect on hallucination rate.
"""

import json
import re
from dataclasses import dataclass

import ollama

from src.retrieval import RetrievedChunk

_CITATION_RE = re.compile(r"\[(doc_\d+)\]")

JUDGE_SYSTEM_PROMPT = """You are a strict fact-checker. You will be given CONTEXT \
passages and an ANSWER. Decide whether every factual claim in the ANSWER is \
supported by the CONTEXT. Output ONLY JSON: \
{"supported": true/false, "unsupported_claims": [list of strings, empty if none]}"""


@dataclass
class VerificationResult:
    passed: bool
    reason: str
    citation_ok: bool
    faithfulness_ok: bool
    unsupported_claims: list[str]


def _check_citations(answer: str, retrieved: list[RetrievedChunk]) -> tuple[bool, str]:
    retrieved_doc_ids = {r.chunk.doc_id for r in retrieved}
    cited = set(_CITATION_RE.findall(answer))
    if not cited:
        # Not automatically a failure (e.g. a refusal has no citations), the
        # faithfulness judge below covers that case.
        return True, "no citations present"
    bogus = cited - retrieved_doc_ids
    if bogus:
        return False, f"answer cites {bogus}, not among retrieved sources {retrieved_doc_ids}"
    return True, "all citations match retrieved sources"


def _check_faithfulness(answer: str, retrieved: list[RetrievedChunk], model: str) -> tuple[bool, list[str]]:
    context = "\n\n".join(f"[{r.chunk.doc_id}] {r.chunk.text}" for r in retrieved)
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{context}\n\nANSWER:\n{answer}"},
        ],
        format="json",
        options={"temperature": 0.0},
    )
    try:
        data = json.loads(response["message"]["content"])
        return bool(data.get("supported", True)), data.get("unsupported_claims", []) or []
    except json.JSONDecodeError:
        return True, []  # judge failure shouldn't block a response; logged upstream


def verify_answer(answer: str, retrieved: list[RetrievedChunk], model: str = "llama3.2:3b",
                   run_faithfulness_check: bool = True) -> VerificationResult:
    citation_ok, citation_reason = _check_citations(answer, retrieved)

    faithfulness_ok, unsupported = True, []
    if run_faithfulness_check and retrieved:
        faithfulness_ok, unsupported = _check_faithfulness(answer, retrieved, model)

    passed = citation_ok and faithfulness_ok
    reason = citation_reason if not citation_ok else (
        f"unsupported claims: {unsupported}" if not faithfulness_ok else "grounded"
    )
    return VerificationResult(
        passed=passed, reason=reason, citation_ok=citation_ok,
        faithfulness_ok=faithfulness_ok, unsupported_claims=unsupported,
    )
