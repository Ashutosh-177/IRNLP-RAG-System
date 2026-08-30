"""
LLM-based reranker: asks the local LLM to score each candidate passage's
relevance to the query on a 0-10 scale, then reorders by that score. Chosen
over a cross-encoder model (the usual choice) specifically to avoid pulling
in a torch/sentence-transformers dependency chain that this environment's
network can't download reliably -- see the report's reranking-method
justification for the accuracy/latency tradeoff this implies versus a
dedicated cross-encoder, which would be the better production choice.

tests/experiments/compare_reranking.py measures this against no reranking.
"""

import json
import re

import ollama

from src.retrieval import RetrievedChunk

DEFAULT_RERANK_MODEL = "llama3.2:3b"

SCORE_SYSTEM_PROMPT = """You score how relevant a passage is to a search query, \
on a scale of 0 (irrelevant) to 10 (directly answers the query). \
Output ONLY JSON: {"score": <integer 0-10>}"""

_SCORE_RE = re.compile(r'"?score"?\s*:\s*(\d+)')


class Reranker:
    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL):
        self.model_name = model_name

    def _score(self, query: str, passage: str) -> float:
        response = ollama.chat(
            model=self.model_name,
            messages=[
                {"role": "system", "content": SCORE_SYSTEM_PROMPT},
                {"role": "user", "content": f"QUERY: {query}\n\nPASSAGE: {passage}"},
            ],
            format="json",
            options={"temperature": 0.0},
        )
        content = response["message"]["content"]
        try:
            return float(json.loads(content).get("score", 0))
        except json.JSONDecodeError:
            match = _SCORE_RE.search(content)
            return float(match.group(1)) if match else 0.0

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_k: int = 5) -> list[RetrievedChunk]:
        if not candidates:
            return []
        scored = [(c, self._score(query, c.chunk.text)) for c in candidates]
        scored.sort(key=lambda pair: -pair[1])
        return [RetrievedChunk(c.chunk, score) for c, score in scored[:top_k]]
