"""Pluggable LLM abstraction with deterministic local fallback and Gemini/OpenAI adapters."""

from __future__ import annotations

import os
import re
from abc import ABC, abstractmethod
from collections.abc import Sequence

from multi_agent_rag.state import ConversationTurn, RetrievedDocument

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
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


def _tokenize(text: str) -> list[str]:
    return [tok for tok in re.findall(r"[a-zA-Z0-9]+", text.lower()) if len(tok) > 1]


class BaseLLM(ABC):
    """Abstract base interface for LLM backends used by pipeline agents."""

    @abstractmethod
    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        """Generate text from a user prompt and optional system prompt."""

    def synthesize_answer(
        self,
        query: str,
        documents: Sequence[RetrievedDocument],
        *,
        running_summary: str = "",
        history: Sequence[ConversationTurn] = (),
    ) -> str:
        """Synthesize a grounded RAG response from retrieved documents."""
        context_blocks = [
            f"[{doc.doc_id}] {doc.content}" for doc in documents
        ]
        context_text = "\n\n".join(context_blocks) if context_blocks else "No documents retrieved."
        history_text = "\n".join(f"{t.role.title()}: {t.content}" for t in history[-4:])

        prompt_parts = []
        if running_summary:
            prompt_parts.append(f"Conversation summary:\n{running_summary}")
        if history_text:
            prompt_parts.append(f"Recent turns:\n{history_text}")
        prompt_parts.append(f"Retrieved context:\n{context_text}")
        prompt_parts.append(f"User question: {query}")
        prompt_parts.append(
            "Answer accurately using the retrieved context and cite document IDs as [doc_id]."
        )
        return self.generate(
            "\n\n".join(prompt_parts),
            system_prompt=(
                "You are a grounded RAG assistant. Rely on the retrieved documents, "
                "acknowledge uncertainty if context is insufficient, and stay concise."
            ),
        )

    def direct_reply(
        self,
        query: str,
        *,
        running_summary: str = "",
        history: Sequence[ConversationTurn] = (),
    ) -> str:
        """Generate a direct response for conversational or non-retrieval queries."""
        history_text = "\n".join(f"{t.role.title()}: {t.content}" for t in history[-4:])
        parts = []
        if running_summary:
            parts.append(f"Conversation summary:\n{running_summary}")
        if history_text:
            parts.append(f"Recent turns:\n{history_text}")
        parts.append(f"User message: {query}")
        return self.generate(
            "\n\n".join(parts),
            system_prompt="You are a helpful, concise AI assistant.",
        )

    def rewrite_query(
        self,
        query: str,
        *,
        running_summary: str = "",
        attempt: int = 1,
    ) -> str:
        """Reformulate a query to improve retrieval recall."""
        prompt = (
            f"Original query: {query}\n"
            f"Conversation summary: {running_summary or 'None'}\n"
            f"Attempt: {attempt}\n"
            "Rewrite the query into concise, search-optimized keywords without changing intent."
        )
        return self.generate(
            prompt,
            system_prompt="Return only the rewritten search query text.",
        ).strip()

    def summarize_conversation(
        self,
        existing_summary: str,
        turns: Sequence[ConversationTurn],
    ) -> str:
        """Condense older conversation turns into a running summary."""
        transcript = "\n".join(f"{t.role.title()}: {t.content}" for t in turns)
        prompt = (
            f"Existing summary:\n{existing_summary or 'None'}\n\n"
            f"New turns to fold into the summary:\n{transcript}\n\n"
            "Produce a concise factual running summary preserving key entities, goals, and answers."
        )
        return self.generate(
            prompt,
            system_prompt="Summarize faithfully in 2-4 concise sentences.",
        ).strip()


class LocalSynthesisLLM(BaseLLM):
    """Deterministic offline LLM for zero-key demos, benchmarks, and unit tests."""

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        _ = system_prompt
        compact = " ".join(prompt.split())
        return compact[:400]

    def synthesize_answer(
        self,
        query: str,
        documents: Sequence[RetrievedDocument],
        *,
        running_summary: str = "",
        history: Sequence[ConversationTurn] = (),
    ) -> str:
        _ = (running_summary, history)
        if not documents:
            return (
                f"I could not find relevant knowledge base documents to answer: '{query}'. "
                "Please ingest relevant sources or refine your question."
            )

        query_terms = {t for t in _tokenize(query) if t not in _STOPWORDS}
        scored_sentences: list[tuple[int, float, str, str]] = []

        for doc in documents:
            sentences = [
                s.strip()
                for s in re.split(r"(?<=[.!?])\s+", doc.content.strip())
                if s.strip()
            ]
            if not sentences:
                sentences = [doc.content.strip()]
            for sentence in sentences:
                sent_terms = set(_tokenize(sentence))
                overlap = len(query_terms & sent_terms)
                scored_sentences.append((overlap, doc.score, doc.doc_id, sentence))

        scored_sentences.sort(key=lambda item: (item[0], item[1]), reverse=True)
        chosen: list[tuple[str, str]] = []
        seen_sentences: set[str] = set()
        for _, _, doc_id, sentence in scored_sentences:
            if sentence in seen_sentences:
                continue
            seen_sentences.add(sentence)
            chosen.append((doc_id, sentence))
            if len(chosen) >= 3:
                break

        summary_body = " ".join(f"{sent} [{doc_id}]" for doc_id, sent in chosen)
        return f"Based on the retrieved knowledge base: {summary_body}"

    def direct_reply(
        self,
        query: str,
        *,
        running_summary: str = "",
        history: Sequence[ConversationTurn] = (),
    ) -> str:
        _ = history
        lowered = query.strip().lower()
        if re.search(r"\b(hi|hello|hey|good\s+(morning|afternoon|evening))\b", lowered):
            return (
                "Hello! I am the LangGraph Multi-Agent RAG assistant. "
                "Ask me a question about your indexed documents or ingest new sources."
            )
        if re.search(r"\b(thanks|thank\s+you)\b", lowered):
            return "You're welcome! Let me know if you have any more questions."
        if re.search(r"\b(who\s+are\s+you|what\s+can\s+you\s+do|help)\b", lowered):
            return (
                "I am a stateful multi-agent RAG pipeline built with LangGraph. "
                "I run input/output safety guardrails, route queries, perform hybrid retrieval "
                "with document grading and query rewriting, and maintain running summaries."
            )
        if running_summary:
            return f"Following up on our conversation ({running_summary}): how else can I help?"
        return (
            "I can help answer questions grounded in your knowledge base. "
            "Ask a specific question or ingest documents via the retriever or /ingest endpoint."
        )

    def rewrite_query(
        self,
        query: str,
        *,
        running_summary: str = "",
        attempt: int = 1,
    ) -> str:
        tokens = [t for t in _tokenize(query) if t not in _STOPWORDS]
        summary_tokens = [
            t for t in _tokenize(running_summary) if t not in _STOPWORDS and t not in tokens
        ]
        expanded = tokens + summary_tokens[:3]
        if not expanded:
            return query.strip()
        if attempt > 1:
            return " ".join(expanded[:6])
        return " ".join(expanded)

    def summarize_conversation(
        self,
        existing_summary: str,
        turns: Sequence[ConversationTurn],
    ) -> str:
        user_points = [
            t.content.strip().rstrip(".!?")
            for t in turns
            if t.role == "user" and t.content.strip()
        ]
        assistant_points = [
            t.content.strip().split(".")[0].strip()
            for t in turns
            if t.role == "assistant" and t.content.strip()
        ]
        segments: list[str] = []
        if existing_summary.strip():
            segments.append(existing_summary.strip().rstrip("."))
        if user_points:
            segments.append("User asked about: " + "; ".join(user_points[:4]))
        if assistant_points:
            segments.append("Assistant covered: " + "; ".join(assistant_points[:3]))
        return ". ".join(segments) + ("." if segments else "")


class GeminiLLM(BaseLLM):
    """Google Gemini adapter backed by the official `google-genai` SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("GEMINI_API_KEY")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY must be set to use GeminiLLM.")
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "google-genai is not installed. Install with `pip install '.[gemini]'`."
            ) from exc
        self._client = genai.Client(api_key=self.api_key)

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        from google.genai import types

        config = (
            types.GenerateContentConfig(system_instruction=system_prompt)
            if system_prompt
            else None
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )
        return (response.text or "").strip()


class OpenAILLM(BaseLLM):
    """OpenAI adapter backed by the official `openai` SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY must be set to use OpenAILLM.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "openai is not installed. Install with `pip install '.[openai]'`."
            ) from exc
        self._client = OpenAI(api_key=self.api_key)

    def generate(self, prompt: str, *, system_prompt: str | None = None) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
        )
        return (response.choices[0].message.content or "").strip()


def create_llm(provider: str | None = None, **kwargs: str) -> BaseLLM:
    """Instantiate an LLM backend from an explicit provider name or `LLM_PROVIDER`."""
    selected = (provider or os.getenv("LLM_PROVIDER", "local")).strip().lower()
    if selected == "local":
        return LocalSynthesisLLM()
    if selected == "gemini":
        return GeminiLLM(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model"),
        )
    if selected == "openai":
        return OpenAILLM(
            api_key=kwargs.get("api_key"),
            model=kwargs.get("model"),
        )
    raise ValueError(f"Unsupported LLM provider: {selected!r}. Use 'local', 'gemini', or 'openai'.")
