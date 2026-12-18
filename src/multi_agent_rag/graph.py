"""LangGraph StateGraph wiring and high-level Multi-Agent RAG pipeline facade."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from multi_agent_rag.agents import PipelineAgents
from multi_agent_rag.guardrails import GuardrailConfig, SafetyGuardrails
from multi_agent_rag.llm import BaseLLM, LocalSynthesisLLM
from multi_agent_rag.retriever import BaseRetriever, HybridLocalRetriever
from multi_agent_rag.state import AgentState, ConversationTurn, RetrievedDocument
from multi_agent_rag.summarizer import ConversationSummarizer


def route_after_router(state: AgentState) -> Literal["rag", "direct", "blocked"]:
    """Select execution branch based on the router node decision."""
    route = state.get("route", "rag")
    if route in ("rag", "direct", "blocked"):
        return route
    return "rag"


def route_after_grading(state: AgentState) -> Literal["generate_answer", "rewrite_query"]:
    """Decide whether to generate an answer or trigger a query-rewrite fallback."""
    grades = state.get("relevance_grades", [])
    if any(grade.relevant for grade in grades):
        return "generate_answer"

    rewrite_count = state.get("rewrite_count", 0)
    max_rewrites = state.get("max_rewrites", 1)
    if rewrite_count < max_rewrites:
        return "rewrite_query"
    return "generate_answer"


def build_rag_graph(agents: PipelineAgents) -> Any:
    """Construct and compile the stateful LangGraph multi-agent RAG workflow."""
    workflow = StateGraph(AgentState)

    workflow.add_node("guardrail_input", agents.guardrail_input)
    workflow.add_node("router", agents.router)
    workflow.add_node("rag_retrieve", agents.rag_retrieve)
    workflow.add_node("grade_documents", agents.grade_documents)
    workflow.add_node("rewrite_query", agents.rewrite_query)
    workflow.add_node("generate_answer", agents.generate_answer)
    workflow.add_node("direct_response", agents.direct_response)
    workflow.add_node("blocked_response", agents.blocked_response)
    workflow.add_node("guardrail_output", agents.guardrail_output)
    workflow.add_node("summarize_history", agents.summarize_history)

    workflow.add_edge(START, "guardrail_input")
    workflow.add_edge("guardrail_input", "router")

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "rag": "rag_retrieve",
            "direct": "direct_response",
            "blocked": "blocked_response",
        },
    )

    workflow.add_edge("rag_retrieve", "grade_documents")
    workflow.add_conditional_edges(
        "grade_documents",
        route_after_grading,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
        },
    )
    workflow.add_edge("rewrite_query", "rag_retrieve")

    workflow.add_edge("generate_answer", "guardrail_output")
    workflow.add_edge("direct_response", "guardrail_output")
    workflow.add_edge("blocked_response", "guardrail_output")
    workflow.add_edge("guardrail_output", "summarize_history")
    workflow.add_edge("summarize_history", END)

    return workflow.compile()


@dataclass
class SessionMemory:
    """In-memory multi-turn conversation buffer and running summary per session."""

    history: list[ConversationTurn] = field(default_factory=list)
    running_summary: str = ""


class MultiAgentRAGPipeline:
    """High-level runnable wrapper managing the compiled LangGraph and session memory."""

    def __init__(
        self,
        *,
        retriever: BaseRetriever | None = None,
        llm: BaseLLM | None = None,
        guardrails: SafetyGuardrails | None = None,
        guardrail_config: GuardrailConfig | None = None,
        summarizer: ConversationSummarizer | None = None,
        top_k: int = 4,
        min_retrieval_score: float = 0.12,
        relevance_threshold: float = 0.25,
        max_rewrites: int = 1,
    ) -> None:
        self.retriever: BaseRetriever = retriever or HybridLocalRetriever()
        self.llm: BaseLLM = llm or LocalSynthesisLLM()
        self.guardrails = guardrails or SafetyGuardrails(config=guardrail_config)
        self.summarizer = summarizer or ConversationSummarizer(llm=self.llm)
        self.agents = PipelineAgents(
            retriever=self.retriever,
            llm=self.llm,
            guardrails=self.guardrails,
            summarizer=self.summarizer,
            top_k=top_k,
            min_retrieval_score=min_retrieval_score,
            relevance_threshold=relevance_threshold,
            max_rewrites=max_rewrites,
        )
        self.graph = build_rag_graph(self.agents)
        self._sessions: dict[str, SessionMemory] = {}

    def ingest_documents(self, documents: Sequence[RetrievedDocument]) -> int:
        """Index documents into the active retriever."""
        return self.retriever.add_documents(documents)

    def get_session(self, session_id: str) -> SessionMemory:
        """Retrieve or initialize session memory for `session_id`."""
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionMemory()
        return self._sessions[session_id]

    def reset_session(self, session_id: str) -> None:
        """Clear stored turns and running summary for a session."""
        self._sessions.pop(session_id, None)

    def run(
        self,
        query: str,
        *,
        session_id: str = "default",
        history: Sequence[ConversationTurn] | None = None,
        running_summary: str | None = None,
        max_rewrites: int | None = None,
    ) -> AgentState:
        """Execute a single turn through the compiled LangGraph workflow."""
        memory = self.get_session(session_id)
        initial_history = list(history) if history is not None else list(memory.history)
        initial_summary = (
            running_summary if running_summary is not None else memory.running_summary
        )

        initial_state: AgentState = {
            "query": query,
            "session_id": session_id,
            "conversation_history": initial_history,
            "running_summary": initial_summary,
            "guardrail_flags": [],
            "retrieved_documents": [],
            "relevance_grades": [],
            "rewrite_count": 0,
            "max_rewrites": (
                max_rewrites if max_rewrites is not None else self.agents.max_rewrites
            ),
            "trace": [],
        }

        final_state: AgentState = self.graph.invoke(initial_state)

        memory.history = list(final_state.get("conversation_history", []))
        memory.running_summary = final_state.get("running_summary", "")
        return final_state
