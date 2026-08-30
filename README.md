# NLP–RAG–Agentic AI System

A fully local, no-API-key system that understands natural-language queries, retrieves
from a document collection, reasons across multiple sources, invokes external tools when
needed, and verifies its own answers before responding — built for the "Intelligent NLP–RAG–
Agentic AI System Design" active learning assignment.

Everything runs through a local [Ollama](https://ollama.com) server: the LLM, the embedding
model, and (in place of a torch-based cross-encoder) the reranker are all served locally, so
the system needs no cloud API keys and no GPU.

## Architecture

```
User Query
   │
   ▼
[NLP / Query Understanding]  → intent classification, entity extraction,
   │                            ambiguity/completeness detection, sub-question
   │                            decomposition (LLM-assisted, JSON output)
   ▼
[Agent / Planner]  (ReAct loop, fixed action space via Ollama tool-calling)
   │  actions: retrieve | calculate | date_diff | ask_clarification | refuse | answer
   ├──────────────┬───────────────┬─────────────────────┐
   ▼              ▼               ▼                     ▼
[RAG Pipeline] [Tools]      [ask_clarification]     [refuse]
   │           (calculator,   (terminal: query is       (terminal: corpus lacks
   │            date_diff)     ambiguous/incomplete)      the needed information)
   ▼
[Retrieval] → [Vector DB (Chroma) + BM25] → [Reciprocal Rank Fusion]
   │
   ▼
[Reranker] (LLM relevance scoring) → top-k passages
   │
   ▼
[LLM generation] (context + inline [doc_id] citations)
   │
   ▼
[Response Verification] → citation-grounding check + LLM-judge faithfulness check
   │                        pass → return answer; fail → flag/hedge
   ▼
Final Answer (+ citations, + verification result)
```

Multi-hop queries: the planner can call `retrieve()` more than once with different
sub-queries, accumulating context across hops before producing a final answer.

Every stage of the retrieval pipeline (chunking, embedding model, retrieval strategy,
reranking, vector store) is built as an independently swappable module specifically so it
can be A/B compared — see `tests/experiments/`.

## Knowledge base

`data/fetch_corpus.py` pulls ~25 real Wikipedia articles (via the public MediaWiki Action
API) across 5 topic clusters — science/Nobel laureates, programming languages,
mountaineering, film, and tech business — chosen because they contain genuine cross-article
relationships, which is what makes the multi-hop test questions in
`tests/test_queries.json` real rather than contrived.

## Setup

Requires [Ollama](https://ollama.com) installed and running locally.

```bash
pip install -r requirements.txt

ollama pull llama3.2:3b            # main LLM (planning, generation, reranking, verification)
ollama pull qwen2.5:3b-instruct    # second LLM, only needed for the LLM-comparison experiment
ollama pull all-minilm             # default embedding model
ollama pull nomic-embed-text       # second embedding model, only needed for that experiment

python data/fetch_corpus.py        # builds data/corpus/articles.json
```

## Usage

```bash
python cli.py                              # interactive REPL
python tests/evaluate.py                   # full labeled test-set evaluation -> tests/results.json
python tests/evaluate.py --no-verify       # verification-step ablation
python tests/evaluate.py --no-rerank       # reranking-step ablation

python tests/experiments/compare_chunking.py
python tests/experiments/compare_embeddings.py
python tests/experiments/compare_retrieval_strategy.py
python tests/experiments/compare_reranking.py
python tests/experiments/compare_vector_store.py
python tests/experiments/compare_llms.py
```

## Repo layout

```
data/
  fetch_corpus.py         builds the knowledge base from real Wikipedia articles
  corpus/articles.json    cached corpus (25 articles, 5 topic clusters)
src/
  chunking.py              fixed-size vs. sentence-aware chunking strategies
  embeddings.py             Ollama-served embedding models (swappable)
  vector_store.py           Chroma + brute-force numpy backends
  retrieval.py              dense / BM25 / hybrid (RRF) retrieval strategies
  reranker.py                LLM-based relevance reranking
  query_understanding.py     NLP layer: intent, entities, ambiguity, decomposition
  agent.py                   ReAct planner/agent (the autonomous decision layer)
  tools.py                   calculator and date-difference tools
  verification.py            citation-grounding + faithfulness verification
  rag_pipeline.py            retrieval -> rerank -> generation
  system.py                  top-level System.ask(query) entrypoint
tests/
  test_queries.json          40 labeled queries across 5 categories
  evaluate.py                 end-to-end evaluation harness
  experiments/                per-component ablation scripts (the "why this choice" evidence)
cli.py                       interactive REPL
```

## Query categories handled

- **Direct retrieval** — single-fact lookups answerable from one document.
- **Multi-hop reasoning** — answers that require combining facts retrieved from two or
  more documents across separate `retrieve()` calls.
- **Calculation / tool use** — questions requiring arithmetic or date math on retrieved
  facts, delegated to the `calculator`/`date_diff` tools rather than done in the model's head.
- **Ambiguous / incomplete queries** — missing referents or comparison targets; the agent
  calls `ask_clarification` instead of guessing.
- **Insufficient information** — questions the corpus genuinely can't answer; the agent
  calls `refuse` instead of hallucinating.

## Design notes

- **Agentic framework**: a small hand-rolled ReAct loop over Ollama's native tool-calling,
  rather than LangChain/LlamaIndex — easier to reason about and debug for this assignment,
  no framework lock-in.
- **Embeddings & reranking run through Ollama** rather than sentence-transformers/torch —
  this keeps the whole system dependency-light and fully local through one runtime; the
  tradeoff (an LLM-scored reranker instead of a dedicated cross-encoder) is discussed in the
  design report along with what a production system would do differently.
