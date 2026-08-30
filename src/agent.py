"""
Agent / planner: a ReAct-style loop built on Ollama's native tool-calling.
This is where the system autonomously decides, per query, whether to
retrieve, do more reasoning hops, invoke a tool, ask for clarification, or
refuse to answer — the decision is made by the model choosing which tool (if
any) to call at each step, not by hard-coded Python branching.

Action space (all exposed as tools the model can call):
- retrieve(query): search the corpus, returns cited passages
- calculator(expression) / date_diff(date_a, date_b, unit): external tools
- ask_clarification(question): terminal — query is ambiguous/incomplete
- refuse(reason): terminal — insufficient information after retrieval
A plain text response with no tool call is treated as the final answer.
"""

import json
from dataclasses import dataclass, field

import ollama

from src.query_understanding import QueryAnalysis, analyze_query
from src.rag_pipeline import RagPipeline
from src.retrieval import RetrievedChunk
from src.tools import ToolError, calculator, date_diff

MAX_STEPS = 6

SYSTEM_PROMPT = """You are the planning agent of a RAG question-answering system. \
You have these tools:

- retrieve(query): search the document corpus, returns cited passages [doc_id].
- calculator(expression): arithmetic on numbers you already have from retrieved facts.
- date_diff(date_a, date_b, unit): difference between two ISO dates.
- ask_clarification(question): call this INSTEAD of answering if the user's query \
is ambiguous or missing information needed to answer it (e.g. unclear which \
entity they mean, a comparison with no stated target).
- refuse(reason): call this INSTEAD of answering if, after retrieving, the \
corpus genuinely does not contain the information needed. Do not guess.

Rules:
- For multi-hop questions, call retrieve() more than once with different \
sub-queries to gather all needed facts before answering.
- For calculation questions, retrieve the needed numeric facts first, THEN \
call calculator or date_diff — never compute in your head.
- When you have enough grounded information, respond with a final answer as \
plain text (no tool call), citing every claim with its [doc_id] tag.
- Never fabricate a citation. Only cite doc_ids that appeared in a retrieve() result."""

TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "retrieve",
            "description": "Search the document corpus for passages relevant to a query.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "search query"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate an arithmetic expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "e.g. '2024 - 1955'"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_diff",
            "description": "Difference between two ISO (YYYY-MM-DD) dates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "date_a": {"type": "string"},
                    "date_b": {"type": "string"},
                    "unit": {"type": "string", "description": "'years' or 'days'"},
                },
                "required": ["date_a", "date_b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_clarification",
            "description": "Ask the user a clarifying question instead of answering an ambiguous query.",
            "parameters": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "refuse",
            "description": "Decline to answer because the corpus lacks the needed information.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
]


@dataclass
class AgentStep:
    tool: str
    arguments: dict
    observation: str


@dataclass
class AgentResult:
    answer: str
    final_action: str  # "answer" | "ask_clarification" | "refuse" | "max_steps_exceeded"
    steps: list[AgentStep] = field(default_factory=list)
    retrieved: list[RetrievedChunk] = field(default_factory=list)
    query_analysis: QueryAnalysis | None = None


def _parse_arguments(raw) -> dict:
    if isinstance(raw, dict):
        return raw
    try:
        return json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}


class Agent:
    def __init__(self, rag_pipeline: RagPipeline, model: str = "llama3.2:3b", max_steps: int = MAX_STEPS,
                 retrieve_k: int = 5):
        self.rag = rag_pipeline
        self.model = model
        self.max_steps = max_steps
        self.retrieve_k = retrieve_k

    def _execute_tool(self, name: str, args: dict, retrieved_accum: list[RetrievedChunk]) -> tuple[str, str | None]:
        """Returns (observation_text, terminal_answer_or_None)."""
        if name == "retrieve":
            query = args.get("query", "")
            hits = self.rag.retrieve_and_rerank(query, retrieve_k=10, final_k=self.retrieve_k)
            retrieved_accum.extend(hits)
            if not hits:
                return "No relevant passages found.", None
            obs = "\n".join(f"[{h.chunk.doc_id}] {h.chunk.text}" for h in hits)
            return obs, None
        if name == "calculator":
            try:
                return calculator(args.get("expression", "")), None
            except ToolError as e:
                return f"TOOL ERROR: {e}", None
        if name == "date_diff":
            try:
                return date_diff(args.get("date_a", ""), args.get("date_b", ""), args.get("unit", "years")), None
            except ToolError as e:
                return f"TOOL ERROR: {e}", None
        if name == "ask_clarification":
            question = args.get("question", "Could you clarify your question?")
            return question, question
        if name == "refuse":
            reason = args.get("reason", "Insufficient information to answer.")
            return reason, reason
        return f"unknown tool: {name}", None

    def run(self, query: str) -> AgentResult:
        analysis = analyze_query(query, model=self.model)
        retrieved_accum: list[RetrievedChunk] = []
        steps: list[AgentStep] = []

        analysis_hint = (
            f"[query-understanding] intent={analysis.intent}, entities={analysis.entities}, "
            f"is_ambiguous={analysis.is_ambiguous} ({analysis.ambiguity_reason}), "
            f"suggested_sub_questions={analysis.sub_questions}"
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{query}\n\n{analysis_hint}"},
        ]

        for _ in range(self.max_steps):
            response = ollama.chat(model=self.model, messages=messages, tools=TOOL_SPECS,
                                    options={"temperature": 0.0})
            msg = response["message"]
            tool_calls = msg.get("tool_calls") or []

            if not tool_calls:
                answer = (msg.get("content") or "").strip()
                if not answer:
                    continue
                return AgentResult(answer=answer, final_action="answer", steps=steps,
                                    retrieved=retrieved_accum, query_analysis=analysis)

            messages.append(msg)
            for call in tool_calls:
                fn = call["function"]
                name = fn["name"]
                args = _parse_arguments(fn.get("arguments", {}))
                observation, terminal_answer = self._execute_tool(name, args, retrieved_accum)
                steps.append(AgentStep(tool=name, arguments=args, observation=observation))
                messages.append({"role": "tool", "content": observation})

                if terminal_answer is not None:
                    final_action = "ask_clarification" if name == "ask_clarification" else "refuse"
                    return AgentResult(answer=terminal_answer, final_action=final_action, steps=steps,
                                        retrieved=retrieved_accum, query_analysis=analysis)

        return AgentResult(
            answer="I wasn't able to reach a confident answer within my reasoning budget.",
            final_action="max_steps_exceeded", steps=steps, retrieved=retrieved_accum, query_analysis=analysis,
        )
