"""Unit tests for the multi-turn running conversation summarizer."""

from __future__ import annotations

from multi_agent_rag.state import ConversationTurn
from multi_agent_rag.summarizer import ConversationSummarizer


def test_summarizer_skips_when_below_thresholds() -> None:
    summarizer = ConversationSummarizer(max_turns=6, keep_recent_turns=2, max_tokens=500)
    history = [
        ConversationTurn(role="user", content="What is LangGraph?"),
        ConversationTurn(role="assistant", content="LangGraph orchestrates stateful agent graphs."),
    ]

    result = summarizer.summarize(history, existing_summary="")

    assert result.was_summarized is False
    assert result.compacted_turns == 0
    assert len(result.recent_history) == 2
    assert result.running_summary == ""


def test_summarizer_compacts_when_turn_limit_exceeded() -> None:
    summarizer = ConversationSummarizer(max_turns=4, keep_recent_turns=2, max_tokens=5000)
    history = [
        ConversationTurn(role="user", content="Explain hybrid retrieval."),
        ConversationTurn(role="assistant", content="It combines BM25 and dense cosine similarity."),
        ConversationTurn(role="user", content="What about guardrails?"),
        ConversationTurn(role="assistant", content="Guardrails detect prompt injections and PII."),
        ConversationTurn(role="user", content="Does it support FastAPI?"),
        ConversationTurn(role="assistant", content="Yes, via POST /chat and POST /ingest."),
    ]

    result = summarizer.summarize(history, existing_summary="")

    assert result.was_summarized is True
    assert result.compacted_turns == 4
    assert len(result.recent_history) == 2
    assert result.recent_history[0].content == "Does it support FastAPI?"
    assert "hybrid retrieval" in result.running_summary.lower()


def test_summarizer_compacts_when_token_budget_exceeded() -> None:
    summarizer = ConversationSummarizer(max_turns=20, keep_recent_turns=2, max_tokens=60)
    long_text = " ".join(["architecture"] * 80)
    history = [
        ConversationTurn(role="user", content=long_text),
        ConversationTurn(role="assistant", content="Here is a detailed architecture overview."),
        ConversationTurn(role="user", content="Thanks, what next?"),
        ConversationTurn(role="assistant", content="Try ingesting documents."),
    ]

    result = summarizer.summarize(history, existing_summary="Previous context: setup complete.")

    assert result.was_summarized is True
    assert result.compacted_turns == 2
    assert len(result.recent_history) == 2
    assert "Previous context: setup complete" in result.running_summary
