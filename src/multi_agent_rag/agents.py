"""Specialized agent nodes for the LangGraph Multi-Agent RAG pipeline."""

from __future__ import annotations

import re

from multi_agent_rag.guardrails import SafetyGuardrails
from multi_agent_rag.llm import BaseLLM, GeminiLLM, LocalSynthesisLLM, OpenAILLM, create_llm
from multi_agent_rag.retriever import BaseRetriever, tokenize
from multi_agent_rag.state import (
    AgentState,
    ConversationTurn,
    DocumentGrade,
    GuardrailResult,
    RouteType,
)
from multi_agent_rag.summarizer import ConversationSummarizer

_CONVERSATIONAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening))[\s!,.?]*$",
        re.IGNORECASE,
    ),
    re.compile(r"^(thanks|thank\s+you|thx|cheers)[\s!,.?]*$", re.IGNORECASE),
    re.compile(
        r"^(who\s+are\s+you|what\s+are\s+you|what\s+can\s+you\s+do|help)[\s!,.?]*$",
        re.IGNORECASE,
    ),
)

_GRADE_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    }
)


class PipelineAgents:
    """Collection of stateful agent nodes orchestrated by LangGraph."""

    def __init__(
        self,
        *,
        retriever: BaseRetriever,
        llm: BaseLLM | None = None,
        guardrails: SafetyGuardrails | None = None,
        summarizer: ConversationSummarizer | None = None,
        top_k: int = 4,
        min_retrieval_score: float = 0.12,
        relevance_threshold: float = 0.25,
        max_rewrites: int = 1,
    ) -> None:
        self.retriever = retriever
        self.llm = llm or LocalSynthesisLLM()
        self.guardrails = guardrails or SafetyGuardrails()
        self.summarizer = summarizer or ConversationSummarizer(llm=self.llm)
        self.top_k = top_k
        self.min_retrieval_score = min_retrieval_score
        self.relevance_threshold = relevance_threshold
        self.max_rewrites = max_rewrites

    def _append_trace(self, state: AgentState, node_name: str) -> list[str]:
        return [*state.get("trace", []), node_name]

    def guardrail_input(self, state: AgentState) -> AgentState:
        """Validate user input against prompt-injection, safety, and topic guardrails."""
        query = state.get("query", "")
        result = self.guardrails.check_input(query)
        existing_flags = list(state.get("guardrail_flags", []))
        merged_flags = list(dict.fromkeys([*existing_flags, *result.flags]))
        return {
            "active_query": result.sanitized_text or query.strip(),
            "input_guardrail": result,
            "guardrail_flags": merged_flags,
            "rewrite_count": state.get("rewrite_count", 0),
            "max_rewrites": state.get("max_rewrites", self.max_rewrites),
            "trace": self._append_trace(state, "guardrail_input"),
        }

    def router(self, state: AgentState) -> AgentState:
        """Route queries to RAG retrieval, direct conversational response, or refusal."""
        input_check = state.get("input_guardrail")
        if input_check is not None and not input_check.allowed:
            return {
                "intent": "policy_violation",
                "route": "blocked",
                "trace": self._append_trace(state, "router"),
            }

        query = (state.get("active_query") or state.get("query", "")).strip()
        if any(pattern.match(query) for pattern in _CONVERSATIONAL_PATTERNS):
            route: RouteType = "direct"
            intent = "conversational"
        else:
            route = "rag"
            intent = "knowledge_retrieval"

        return {
            "intent": intent,
            "route": route,
            "trace": self._append_trace(state, "router"),
        }

    def rag_retrieve(self, state: AgentState) -> AgentState:
        """Retrieve candidate context chunks from the configured hybrid retriever."""
        active_query = state.get("active_query") or state.get("query", "")
        docs = self.retriever.retrieve(
            active_query,
            top_k=self.top_k,
            min_score=self.min_retrieval_score,
        )
        return {
            "retrieved_documents": docs,
            "trace": self._append_trace(state, "rag_retrieve"),
        }

    def grade_documents(self, state: AgentState) -> AgentState:
        """Grade retrieved documents for semantic and lexical relevance."""
        active_query = state.get("active_query") or state.get("query", "")
        query_terms = {t for t in tokenize(active_query) if t not in _GRADE_STOPWORDS}
        docs = state.get("retrieved_documents", [])

        grades: list[DocumentGrade] = []
        for doc in docs:
            doc_terms = set(tokenize(doc.content))
            overlap_ratio = (
                len(query_terms & doc_terms) / len(query_terms) if query_terms else 0.0
            )
            grade_score = round(min(1.0, 0.60 * doc.score + 0.40 * overlap_ratio), 4)
            is_relevant = grade_score >= self.relevance_threshold and (
                overlap_ratio > 0.0 or doc.dense_score >= 0.45
            )
            reason = (
                "Document matches query terms and hybrid score threshold."
                if is_relevant
                else "Insufficient lexical overlap or hybrid relevance score."
            )
            grades.append(
                DocumentGrade(
                    doc_id=doc.doc_id,
                    relevant=is_relevant,
                    score=grade_score,
                    reason=reason,
                )
            )

        return {
            "relevance_grades": grades,
            "trace": self._append_trace(state, "grade_documents"),
        }

    def rewrite_query(self, state: AgentState) -> AgentState:
        """Rewrite the active query when initial retrieval lacks relevant hits."""
        current_query = state.get("active_query") or state.get("query", "")
        next_attempt = state.get("rewrite_count", 0) + 1
        rewritten = self.llm.rewrite_query(
            current_query,
            running_summary=state.get("running_summary", ""),
            attempt=next_attempt,
        )
        return {
            "active_query": rewritten or current_query,
            "rewrite_count": next_attempt,
            "trace": self._append_trace(state, "rewrite_query"),
        }

    def generate_answer(self, state: AgentState) -> AgentState:
        """Synthesize a grounded answer from relevant retrieved documents."""
        query = state.get("query", "")
        docs = state.get("retrieved_documents", [])
        grades = state.get("relevance_grades", [])
        relevant_ids = {grade.doc_id for grade in grades if grade.relevant}
        relevant_docs = [doc for doc in docs if doc.doc_id in relevant_ids]

        answer = self.llm.synthesize_answer(
            query,
            relevant_docs,
            running_summary=state.get("running_summary", ""),
            history=state.get("conversation_history", []),
        )
        return {
            "draft_answer": answer,
            "trace": self._append_trace(state, "generate_answer"),
        }

    def direct_response(self, state: AgentState) -> AgentState:
        """Handle conversational turns directly without invoking the retriever."""
        query = state.get("active_query") or state.get("query", "")
        answer = self.llm.direct_reply(
            query,
            running_summary=state.get("running_summary", ""),
            history=state.get("conversation_history", []),
        )
        return {
            "draft_answer": answer,
            "trace": self._append_trace(state, "direct_response"),
        }

    def blocked_response(self, state: AgentState) -> AgentState:
        """Return a safe refusal explaining why the query was blocked."""
        input_check: GuardrailResult | None = state.get("input_guardrail")
        reasons = input_check.reasons if input_check else []
        detail = f" Reason: {' '.join(reasons)}" if reasons else ""
        refusal = (
            "I cannot process this request because it triggered safety guardrails."
            f"{detail}"
        )
        return {
            "draft_answer": refusal,
            "trace": self._append_trace(state, "blocked_response"),
        }

    def guardrail_output(self, state: AgentState) -> AgentState:
        """Validate and sanitize the draft response before returning it to the user."""
        draft = state.get("draft_answer", "")
        result = self.guardrails.check_output(draft)
        existing_flags = list(state.get("guardrail_flags", []))
        merged_flags = list(dict.fromkeys([*existing_flags, *result.flags]))
        return {
            "output_guardrail": result,
            "guardrail_flags": merged_flags,
            "final_answer": result.sanitized_text or draft,
            "trace": self._append_trace(state, "guardrail_output"),
        }

    def summarize_history(self, state: AgentState) -> AgentState:
        """Append the completed turn and compact history when turn/token thresholds trigger."""
        history = list(state.get("conversation_history", []))
        query = state.get("query", "").strip()
        answer = state.get("final_answer", "").strip()
        if query:
            history.append(ConversationTurn(role="user", content=query))
        if answer:
            history.append(ConversationTurn(role="assistant", content=answer))

        summary_result = self.summarizer.summarize(
            history,
            existing_summary=state.get("running_summary", ""),
        )
        return {
            "conversation_history": summary_result.recent_history,
            "running_summary": summary_result.running_summary,
            "trace": self._append_trace(state, "summarize_history"),
        }


__all__ = [
    "BaseLLM",
    "GeminiLLM",
    "LocalSynthesisLLM",
    "OpenAILLM",
    "PipelineAgents",
    "create_llm",
]
