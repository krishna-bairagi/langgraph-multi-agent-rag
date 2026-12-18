"""Typed state schema and shared domain models for the Multi-Agent RAG graph."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from pydantic import BaseModel, Field

RouteType = Literal["rag", "direct", "blocked"]
GuardrailStage = Literal["input", "output"]


class ConversationTurn(BaseModel):
    """A single turn in a multi-turn conversation."""

    role: Literal["user", "assistant", "system"]
    content: str


class RetrievedDocument(BaseModel):
    """A document returned by a retriever with hybrid scoring metadata."""

    doc_id: str
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    score: float = 0.0
    lexical_score: float = 0.0
    dense_score: float = 0.0


class DocumentGrade(BaseModel):
    """Relevance assessment for a retrieved document."""

    doc_id: str
    relevant: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str = ""


class GuardrailResult(BaseModel):
    """Structured outcome produced by input or output safety guardrails."""

    allowed: bool
    stage: GuardrailStage = "input"
    flags: list[str] = Field(default_factory=list)
    reasons: list[str] = Field(default_factory=list)
    sanitized_text: str | None = None
    severity: Literal["none", "low", "medium", "high"] = "none"


class AgentState(TypedDict, total=False):
    """Stateful LangGraph payload shared across all pipeline nodes."""

    query: str
    active_query: str
    session_id: str
    intent: str
    route: RouteType
    retrieved_documents: list[RetrievedDocument]
    relevance_grades: list[DocumentGrade]
    rewrite_count: int
    max_rewrites: int
    guardrail_flags: list[str]
    input_guardrail: GuardrailResult
    output_guardrail: GuardrailResult
    conversation_history: list[ConversationTurn]
    running_summary: str
    draft_answer: str
    final_answer: str
    trace: list[str]
