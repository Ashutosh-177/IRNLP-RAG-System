"""
Top-level entrypoint: builds the index once, then answers queries end-to-end
through NLP understanding -> agent/planner -> RAG/tools -> verification.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.agent import Agent, AgentResult
from src.chunking import chunk_corpus
from src.embeddings import DEFAULT_MODEL, Embedder
from src.rag_pipeline import RagPipeline
from src.reranker import Reranker
from src.retrieval import Retriever
from src.vector_store import ChromaVectorStore
from src.verification import VerificationResult, verify_answer

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus" / "articles.json"


@dataclass
class SystemResponse:
    query: str
    answer: str
    final_action: str
    citations: list[str] = field(default_factory=list)
    verification: VerificationResult | None = None
    agent_result: AgentResult | None = None


class System:
    def __init__(self, llm_model: str = "llama3.2:3b", embed_model: str = DEFAULT_MODEL,
                 use_reranker: bool = True, run_verification: bool = True,
                 chunk_strategy: str = "sentence_aware"):
        self.llm_model = llm_model
        self.run_verification = run_verification

        with open(CORPUS_PATH, encoding="utf-8") as f:
            articles = json.load(f)
        chunks = chunk_corpus(articles, strategy=chunk_strategy)

        embedder = Embedder(embed_model)
        retriever = Retriever(chunks, embedder, vector_store_cls=ChromaVectorStore)
        reranker = Reranker() if use_reranker else None
        self.rag = RagPipeline(retriever, reranker=reranker, llm_model=llm_model)
        self.agent = Agent(self.rag, model=llm_model)

    def ask(self, query: str) -> SystemResponse:
        result = self.agent.run(query)

        verification = None
        if self.run_verification and result.final_action == "answer":
            verification = verify_answer(result.answer, result.retrieved, model=self.llm_model)
            if not verification.passed:
                result.answer += (
                    f"\n\n[Note: this answer did not fully pass grounding verification — {verification.reason}]"
                )

        citations = sorted({r.chunk.doc_id for r in result.retrieved})
        return SystemResponse(
            query=query, answer=result.answer, final_action=result.final_action,
            citations=citations, verification=verification, agent_result=result,
        )
