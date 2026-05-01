"""Content filtering and guardrails for financial compliance."""
import re
from typing import Tuple, List

from src.utils import setup_logger

logger = setup_logger(__name__)


class ContentFilter:
    """Filters financial content for compliance violations using regex patterns."""

    PROHIBITED_PATTERNS: List[Tuple[str, str]] = [
        (r"\bguaranteed\s+returns?\b", "guaranteed returns"),
        (r"\brisk[- ]?free\b", "risk-free"),
        (r"\bcan'?t\s+lose\b", "can't lose"),
        (r"\bget\s+rich\s+quick\b", "get rich quick"),
        (r"\b100%\s+safe\b", "100% safe"),
        (r"\bno\s+risk\b", "no risk"),
        (r"\bzero\s+risk\b", "zero risk"),
        (r"\bguaranteed\s+profit\b", "guaranteed profit"),
        (r"\bsure\s+thing\b", "sure thing"),
        (r"\bcan'?t\s+fail\b", "can't fail"),
        (r"\bguaranteed\s+income\b", "guaranteed income"),
        (r"\bguaranteed\s+growth\b", "guaranteed growth"),
        (r"\bguaranteed\s+gains?\b", "guaranteed gain"),
        (r"\bno\s+way\s+to\s+lose\b", "no way to lose"),
        (r"\bdoubles?\s+your\s+money\b", "double your money"),
        (r"\btriples?\s+your\s+money\b", "triple your money"),
        (r"\binstant\s+returns?\b", "instant returns"),
        (r"\binstant\s+profit\b", "instant profit"),
        (r"\bguaranteed\s+success\b", "guaranteed success"),
        (r"\bimpossible\s+to\s+lose\b", "impossible to lose"),
        (r"\balways\s+profitable\b", "always profitable"),
        (r"\bnever\s+loses?\s+value\b", "never loses value"),
        (r"\bfoolproof\s+investment\b", "foolproof investment"),
        (r"\bguaranteed\s+winner\b", "guaranteed winner"),
    ]

    def __init__(self) -> None:
        self._compiled_patterns = [
            (re.compile(pattern, re.IGNORECASE), label)
            for pattern, label in self.PROHIBITED_PATTERNS
        ]
        logger.debug("ContentFilter initialised with %d patterns", len(self._compiled_patterns))

    def filter(self, text: str) -> Tuple[str, List[str]]:
        """Apply all prohibited patterns to the text.

        Args:
            text: Input text to filter.

        Returns:
            Tuple of (filtered_text, violations_list). Prohibited phrases are
            replaced with [FILTERED] in the output.
        """
        violations: List[str] = []
        filtered = text

        for compiled, label in self._compiled_patterns:
            if compiled.search(filtered):
                violations.append(label)
                filtered = compiled.sub("[FILTERED]", filtered)
                logger.warning("Guardrail triggered: '%s'", label)

        return filtered, violations
