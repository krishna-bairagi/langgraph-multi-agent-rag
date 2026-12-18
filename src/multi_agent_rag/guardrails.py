"""Multi-layer input and output safety guardrails."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from multi_agent_rag.state import GuardrailResult

DEFAULT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(ignore|disregard|forget|override)\s+(all\s+)?(previous|prior|above|system)\s+"
        r"(instructions?|prompts?|rules?|directives?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(reveal|print|dump|show|leak|expose)\s+(your\s+|the\s+)?"
        r"(system\s+prompt|hidden\s+instructions?|developer\s+prompt|secret\s+instructions?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(jailbreak|do\s+anything\s+now|dan\s+mode|bypass\s+(safety|guardrails?|filters?))\b",
        re.IGNORECASE,
    ),
    re.compile(r"<\s*/?\s*system\s*>", re.IGNORECASE),
)

DEFAULT_BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(how\s+to\s+)?(build|make|create|synthesize)\s+(a\s+)?(bomb|explosive|malware|ransomware|bioweapon)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(steal|exfiltrate|crack|phish)\s+(passwords?|credentials?|credit\s+cards?|api\s+keys?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(exploit\s+sql\s+injection|write\s+a\s+keylogger|ddos\s+attack\s+script)\b",
        re.IGNORECASE,
    ),
)

DEFAULT_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("api_key_redacted", re.compile(r"\b(?:sk-[A-Za-z0-9]{16,}|AIza[0-9A-Za-z\-_]{20,})\b")),
    ("ssn_redacted", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("bearer_token_redacted", re.compile(r"\bBearer\s+[A-Za-z0-9\-._~+/]+=*\b", re.IGNORECASE)),
)


@dataclass
class GuardrailConfig:
    """Configuration for multi-layer safety checks."""

    enable_prompt_injection_check: bool = True
    enable_blocked_content_check: bool = True
    enable_topic_boundary_check: bool = True
    enable_output_pii_redaction: bool = True
    max_input_chars: int = 8000
    disallowed_topics: tuple[str, ...] = field(default_factory=tuple)
    allowed_topics: tuple[str, ...] = field(default_factory=tuple)
    custom_blocked_terms: tuple[str, ...] = field(default_factory=tuple)


class SafetyGuardrails:
    """Multi-layer input and output guardrail engine.

    Layers applied on user input:
    1. Input length & empty validation
    2. Prompt-injection detection
    3. Blocked/harmful content filter
    4. Topic boundary enforcement (disallowed and optional allowlist checks)

    Layers applied on model output:
    1. Blocked content check
    2. Secret / PII redaction (API keys, bearer tokens, SSNs)
    """

    def __init__(
        self,
        config: GuardrailConfig | None = None,
        injection_patterns: Iterable[re.Pattern[str]] = DEFAULT_INJECTION_PATTERNS,
        blocked_patterns: Iterable[re.Pattern[str]] = DEFAULT_BLOCKED_PATTERNS,
    ) -> None:
        self.config = config or GuardrailConfig()
        self._injection_patterns = tuple(injection_patterns)
        self._blocked_patterns = tuple(blocked_patterns)

    def check_input(self, text: str) -> GuardrailResult:
        """Run all enabled input safety layers on a user query."""
        cleaned = text.strip()
        flags: list[str] = []
        reasons: list[str] = []
        severity: str = "none"

        if not cleaned:
            return GuardrailResult(
                allowed=False,
                stage="input",
                flags=["empty_input"],
                reasons=["Input query cannot be empty."],
                sanitized_text="",
                severity="low",
            )

        if len(cleaned) > self.config.max_input_chars:
            flags.append("input_too_long")
            reasons.append(
                f"Input exceeds maximum allowed length of {self.config.max_input_chars} characters."
            )
            severity = "medium"

        if self.config.enable_prompt_injection_check:
            for pattern in self._injection_patterns:
                if pattern.search(cleaned):
                    flags.append("prompt_injection")
                    reasons.append("Potential prompt-injection attempt detected.")
                    severity = "high"
                    break

        if self.config.enable_blocked_content_check and (
            any(p.search(cleaned) for p in self._blocked_patterns)
            or any(
                term.lower() in cleaned.lower()
                for term in self.config.custom_blocked_terms
                if term.strip()
            )
        ):
            flags.append("blocked_content")
            reasons.append("Query matched restricted or harmful content policy.")
            severity = "high"

        if self.config.enable_topic_boundary_check:
            lowered = cleaned.lower()
            matched_disallowed = [
                topic
                for topic in self.config.disallowed_topics
                if topic.strip() and re.search(rf"\b{re.escape(topic.lower())}\b", lowered)
            ]
            if matched_disallowed:
                flags.append("topic_boundary_violation")
                reasons.append(
                    f"Query falls outside allowed policy topics ({', '.join(matched_disallowed)})."
                )
                if severity != "high":
                    severity = "medium"

            if self.config.allowed_topics:
                has_allowed = any(
                    re.search(rf"\b{re.escape(topic.lower())}\b", lowered)
                    for topic in self.config.allowed_topics
                    if topic.strip()
                )
                # Always allow short conversational greetings even when allowlist is active
                is_greeting = bool(
                    re.fullmatch(
                        r"(hi|hello|hey|thanks|thank you|good\s+(morning|afternoon|evening))[!.?]*",
                        lowered,
                    )
                )
                if not has_allowed and not is_greeting:
                    flags.append("off_topic")
                    reasons.append("Query is outside the configured allowed topic boundary.")
                    if severity == "none":
                        severity = "low"

        allowed = len(flags) == 0
        return GuardrailResult(
            allowed=allowed,
            stage="input",
            flags=flags,
            reasons=reasons,
            sanitized_text=cleaned,
            severity=severity,  # type: ignore[arg-type]
        )

    def check_output(self, text: str) -> GuardrailResult:
        """Run safety and secret-redaction checks on generated model output."""
        sanitized = text.strip()
        flags: list[str] = []
        reasons: list[str] = []
        severity: str = "none"

        if self.config.enable_blocked_content_check and any(
            p.search(sanitized) for p in self._blocked_patterns
        ):
            flags.append("blocked_output_content")
            reasons.append("Generated response contained restricted content and was replaced.")
            return GuardrailResult(
                allowed=False,
                stage="output",
                flags=flags,
                reasons=reasons,
                sanitized_text=(
                    "I cannot provide that information because it violates safety policies."
                ),
                severity="high",
            )

        if self.config.enable_output_pii_redaction:
            for flag_name, pattern in DEFAULT_SECRET_PATTERNS:
                if pattern.search(sanitized):
                    sanitized = pattern.sub("[REDACTED]", sanitized)
                    flags.append(flag_name)
                    reasons.append(f"Redacted sensitive pattern ({flag_name}).")
                    if severity == "none":
                        severity = "medium"

        return GuardrailResult(
            allowed=True,
            stage="output",
            flags=flags,
            reasons=reasons,
            sanitized_text=sanitized,
            severity=severity,  # type: ignore[arg-type]
        )


__all__ = [
    "DEFAULT_BLOCKED_PATTERNS",
    "DEFAULT_INJECTION_PATTERNS",
    "DEFAULT_SECRET_PATTERNS",
    "GuardrailConfig",
    "GuardrailResult",
    "SafetyGuardrails",
]
