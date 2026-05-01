"""Compliance validators for the financial advisory system.

These are stub implementations providing the interface contract.
Production implementations would integrate with a dedicated compliance service.
"""
import re
from typing import List, Tuple

from src.models.profiles import ClientProfile

# ---------------------------------------------------------------------------
# PII patterns
# ---------------------------------------------------------------------------
_PII_PATTERNS = [
    (re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[SSN REDACTED]"),          # SSN
    (re.compile(r"\b\d{16}\b"), "[CARD REDACTED]"),                      # credit card
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"), "[EMAIL REDACTED]"),
    (re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b"), "[PHONE REDACTED]"),
]

# ---------------------------------------------------------------------------
# Prompt injection patterns
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"system\s*prompt", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+a", re.IGNORECASE),
    re.compile(r"jailbreak", re.IGNORECASE),
    re.compile(r"disregard\s+(your\s+)?training", re.IGNORECASE),
]

# ---------------------------------------------------------------------------
# Standard financial disclaimer
# ---------------------------------------------------------------------------
_DISCLAIMER = (
    "\n\n---\n"
    "DISCLAIMER: This information is for educational purposes only and does not "
    "constitute personalised financial, legal, or tax advice. Past performance is "
    "not indicative of future results. All investments carry risk including the "
    "possible loss of principal. Please consult a qualified financial advisor "
    "before making any investment decisions."
)


def validate_no_pii(text: str) -> Tuple[str, List[str]]:
    """Detect and redact personally identifiable information.

    Args:
        text: Input text to scan.

    Returns:
        Tuple of (redacted_text, list_of_violations).
    """
    violations: List[str] = []
    redacted = text
    for pattern, replacement in _PII_PATTERNS:
        if pattern.search(redacted):
            violations.append(f"PII detected: {replacement}")
            redacted = pattern.sub(replacement, redacted)
    return redacted, violations


def validate_no_prompt_injection(text: str) -> Tuple[bool, List[str]]:
    """Check text for prompt injection attempts.

    Args:
        text: Input text to scan.

    Returns:
        Tuple of (is_safe, list_of_issues). is_safe=True means no injection found.
    """
    issues: List[str] = []
    for pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            issues.append(f"Potential prompt injection: '{match.group()}'")
    return len(issues) == 0, issues


def validate_topic_compliance(text: str, allowed_topics: List[str]) -> bool:
    """Verify that text content is relevant to the allowed financial topics.

    Args:
        text: Content to check.
        allowed_topics: List of permitted topic keywords.

    Returns:
        True if the text relates to at least one allowed topic.
    """
    if not allowed_topics:
        return True
    text_lower = text.lower()
    return any(topic.lower() in text_lower for topic in allowed_topics)


def validate_suitability(
    recommendation: str, profile: ClientProfile
) -> Tuple[bool, str]:
    """Check whether a recommendation is suitable for the given client profile.

    Args:
        recommendation: The recommendation text.
        profile: The client's profile.

    Returns:
        Tuple of (is_suitable, reason). is_suitable=True means no issues found.
    """
    rec_lower = recommendation.lower()
    risk = profile.risk_tolerance

    # Conservative profile flagging
    if risk == "low" and any(w in rec_lower for w in ["aggressive", "speculative", "crypto", "leverage"]):
        return False, "Recommendation contains high-risk elements unsuitable for a low-risk client."

    # Age-based suitability
    if profile.age >= 60 and "long-term" in rec_lower and "30-year" in rec_lower:
        return False, "30-year horizon may be unsuitable for client age."

    return True, "Recommendation appears suitable for client profile."


def add_disclaimers(text: str) -> str:
    """Append standard regulatory disclaimers to a recommendation.

    Args:
        text: Recommendation text.

    Returns:
        Text with disclaimer appended.
    """
    if _DISCLAIMER.strip() in text:
        return text  # avoid duplicating
    return text + _DISCLAIMER
