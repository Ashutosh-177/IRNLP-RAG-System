"""
Ties retrieval -> rerank -> context assembly -> generation into one call.
This is what the agent's `retrieve` action invokes; it does not decide
*whether* to retrieve or how many hops are needed — that's the planner's job
(src/agent.py). This module just executes one retrieval+generation step well.
"""

from dataclasses import dataclass

import ollama

from src.reranker import Reranker
from src.retrieval import Retriever, RetrievedChunk

GENERATION_SYSTEM_PROMPT = """You answer questions using ONLY the numbered context \
passages provided below. Rules:
- Cite the source of every factual claim inline using its tag, e.g. [doc_003].
- If the context does not contain enough information to answer, say exactly: \
"I don't have enough information in the provided sources to answer this." \
Do not guess or use outside knowledge.
- Be concise and direct."""


@dataclass
class RagResult:
    answer: str
    retrieved: list[RetrievedChunk]


class RagPipeline:
    def __init__(self, retriever: Retriever, reranker: Reranker | None = None, llm_model: str = "llama3.2:3b"):
        self.retriever = retriever
        self.reranker = reranker
        self.llm_model = llm_model

    def retrieve_and_rerank(self, query: str, retrieve_k: int = 10, final_k: int = 5,
                             strategy: str = "hybrid") -> list[RetrievedChunk]:
        candidates = self.retriever.retrieve(query, k=retrieve_k, strategy=strategy)
        if self.reranker:
            return self.reranker.rerank(query, candidates, top_k=final_k)
        return candidates[:final_k]

    def generate(self, query: str, retrieved: list[RetrievedChunk]) -> str:
        if not retrieved:
            return "I don't have enough information in the provided sources to answer this."
        context = "\n\n".join(f"[{r.chunk.doc_id}] {r.chunk.text}" for r in retrieved)
        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": GENERATION_SYSTEM_PROMPT},
                {"role": "user", "content": f"CONTEXT:\n{context}\n\nQUESTION: {query}"},
            ],
            options={"temperature": 0.0},
        )
        return response["message"]["content"].strip()

    def answer(self, query: str, retrieve_k: int = 10, final_k: int = 5, strategy: str = "hybrid") -> RagResult:
        retrieved = self.retrieve_and_rerank(query, retrieve_k, final_k, strategy)
        answer = self.generate(query, retrieved)
        return RagResult(answer=answer, retrieved=retrieved)
