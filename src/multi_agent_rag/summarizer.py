"""Running multi-turn conversation summarizer to prevent context-window overflow."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from multi_agent_rag.llm import BaseLLM, LocalSynthesisLLM
from multi_agent_rag.state import ConversationTurn


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars per token)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


@dataclass
class SummaryResult:
    """Output of a conversation compaction pass."""

    running_summary: str
    recent_history: list[ConversationTurn]
    was_summarized: bool
    compacted_turns: int


class ConversationSummarizer:
    """Compacts older conversation turns into a running summary when thresholds are exceeded."""

    def __init__(
        self,
        llm: BaseLLM | None = None,
        *,
        max_turns: int = 6,
        keep_recent_turns: int = 2,
        max_tokens: int = 1200,
        max_summary_chars: int = 1600,
    ) -> None:
        if max_turns < 2:
            raise ValueError("max_turns must be at least 2")
        if keep_recent_turns < 0 or keep_recent_turns >= max_turns:
            raise ValueError("keep_recent_turns must satisfy 0 <= keep_recent_turns < max_turns")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        self.llm = llm or LocalSynthesisLLM()
        self.max_turns = max_turns
        self.keep_recent_turns = keep_recent_turns
        self.max_tokens = max_tokens
        self.max_summary_chars = max_summary_chars

    def history_token_count(
        self,
        history: Sequence[ConversationTurn],
        running_summary: str = "",
    ) -> int:
        """Estimate total tokens across summary and active conversation turns."""
        total = estimate_tokens(running_summary)
        for turn in history:
            total += estimate_tokens(turn.content) + 4
        return total

    def needs_summarization(
        self,
        history: Sequence[ConversationTurn],
        running_summary: str = "",
    ) -> bool:
        """Return True when turn count or token budget exceeds configured thresholds."""
        if len(history) > self.max_turns:
            return True
        return (
            len(history) > self.keep_recent_turns
            and self.history_token_count(history, running_summary) > self.max_tokens
        )

    def summarize(
        self,
        history: Sequence[ConversationTurn],
        existing_summary: str = "",
    ) -> SummaryResult:
        """Fold older turns into `existing_summary` when thresholds are crossed."""
        turns = list(history)
        if not self.needs_summarization(turns, existing_summary):
            return SummaryResult(
                running_summary=existing_summary,
                recent_history=turns,
                was_summarized=False,
                compacted_turns=0,
            )

        split_idx = (
            len(turns) - self.keep_recent_turns if self.keep_recent_turns > 0 else len(turns)
        )
        to_compact = turns[:split_idx]
        to_keep = turns[split_idx:]

        updated_summary = self.llm.summarize_conversation(existing_summary, to_compact).strip()
        if len(updated_summary) > self.max_summary_chars:
            updated_summary = updated_summary[: self.max_summary_chars - 3].rstrip() + "..."

        return SummaryResult(
            running_summary=updated_summary,
            recent_history=to_keep,
            was_summarized=True,
            compacted_turns=len(to_compact),
        )
