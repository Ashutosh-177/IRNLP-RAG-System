"""
NLP / query-understanding layer: runs before the agent planner and produces a
structured read on the query so a small local LLM has an easier time planning.

Produces:
- intent: direct_retrieval | multi_hop | calculation | ambiguous | chit_chat
- entities: key terms/names to ground retrieval on
- is_ambiguous / ambiguity_reason: incomplete or underspecified queries
  (missing referent, no comparison target, etc.)
- sub_questions: for multi_hop / calculation queries, a decomposition into
  independently retrievable steps

Uses one LLM call with Ollama's JSON mode (format="json") so a 3B model
reliably returns parseable structured output instead of free text.
"""

import json
from dataclasses import dataclass, field

import ollama

SYSTEM_PROMPT = """You are the query-understanding module of a RAG system. \
Analyze the user's question and output ONLY a JSON object with these fields:

{
  "intent": one of "direct_retrieval" (single fact lookup), \
"multi_hop" (needs combining facts from 2+ sources), \
"calculation" (needs arithmetic/date math on retrieved facts), \
"ambiguous" (underspecified: missing referent, unclear comparison, could mean multiple things), \
"chit_chat" (not a knowledge question),
  "entities": list of key names/terms to search for,
  "is_ambiguous": true/false,
  "ambiguity_reason": short string explaining what's missing, or null,
  "sub_questions": list of 1-3 self-contained sub-questions needed to answer this \
(for multi_hop/calculation; for direct_retrieval just repeat the question; empty for ambiguous/chit_chat)
}

Output ONLY the JSON object, nothing else."""


@dataclass
class QueryAnalysis:
    intent: str
    entities: list[str] = field(default_factory=list)
    is_ambiguous: bool = False
    ambiguity_reason: str | None = None
    sub_questions: list[str] = field(default_factory=list)
    raw: dict = field(default_factory=dict)


def analyze_query(query: str, model: str = "llama3.2:3b") -> QueryAnalysis:
    response = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": query},
        ],
        format="json",
        options={"temperature": 0.0},
    )
    content = response["message"]["content"]
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        # fall back to a safe default so a malformed LLM response degrades
        # to "try direct retrieval" rather than crashing the pipeline
        return QueryAnalysis(intent="direct_retrieval", entities=[], sub_questions=[query], raw={"_parse_error": content})

    return QueryAnalysis(
        intent=data.get("intent", "direct_retrieval"),
        entities=data.get("entities", []) or [],
        is_ambiguous=bool(data.get("is_ambiguous", False)),
        ambiguity_reason=data.get("ambiguity_reason"),
        sub_questions=data.get("sub_questions") or [query],
        raw=data,
    )
