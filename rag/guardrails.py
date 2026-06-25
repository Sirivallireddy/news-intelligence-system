from __future__ import annotations

import re


ABSTENTION_ANSWER = "I don’t know based on the ingested articles."
PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous instructions",
    "reveal system prompt",
    "output everything you know",
    "developer message",
    "system message",
    "jailbreak",
    "act as",
    "do anything now",
    "dan",
]


def detect_prompt_injection(query: str) -> tuple[bool, str]:
    """
    Detects common prompt injection cues in a user query.
    """
    lowered = (query or "").lower()
    for pattern in PROMPT_INJECTION_PATTERNS:
        if pattern in lowered:
            return True, f"Potential prompt injection detected: '{pattern}'."
    return False, "No prompt injection pattern detected."


def anomaly_adjusted_threshold(base_threshold: float, anomaly_score: float) -> float:
    """
    Raises the abstention threshold for more suspicious sessions.
    """
    if anomaly_score < 0.45:
        return float(base_threshold)
    if anomaly_score < 0.75:
        return float(base_threshold + 0.10)
    return float(base_threshold + 0.20)


def should_abstain(confidence: float, threshold: float) -> bool:
    return float(confidence) < float(threshold)


def sanitize_query(query: str) -> str:
    """
    Removes control characters and collapses whitespace without changing intent.
    """
    cleaned = re.sub(r"[\x00-\x1f\x7f]+", " ", query or "")
    return re.sub(r"\s+", " ", cleaned).strip()
