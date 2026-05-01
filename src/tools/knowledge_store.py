"""Knowledge-base lookup tool that reads from a local JSON file."""
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Set

from src.utils import setup_logger

logger = setup_logger(__name__)


class KnowledgeStoreTool:
    """Searches a local financial knowledge base for relevant topics."""

    def __init__(self, kb_path: str = "knowledge_base.json") -> None:
        self.kb_path = Path(kb_path)
        self._kb: Dict[str, Any] = {}
        self._load()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Load the knowledge base JSON from disk."""
        try:
            with self.kb_path.open("r", encoding="utf-8") as fh:
                self._kb = json.load(fh)
            logger.debug("Loaded knowledge base with %d topics", len(self._kb))
        except FileNotFoundError:
            logger.warning("Knowledge base file not found: %s", self.kb_path)
            self._kb = {}
        except json.JSONDecodeError as exc:
            logger.error("Failed to parse knowledge base: %s", exc)
            self._kb = {}

    @staticmethod
    def _tokenize(text: str) -> Set[str]:
        """Extract lower-cased word tokens from text."""
        return {w.lower() for w in re.findall(r"\b\w+\b", text)}

    def _matches_topic(self, query_tokens: Set[str], topic_data: Dict[str, Any]) -> bool:
        """Return True if any keyword in the topic overlaps with query tokens."""
        keywords: List[str] = topic_data.get("keywords", [])
        for kw in keywords:
            kw_tokens = self._tokenize(kw)
            if kw_tokens & query_tokens:
                return True
        return False

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def execute(self, query: str) -> Dict[str, Any]:
        """Search the knowledge base for topics matching the query.

        Args:
            query: The search query string.

        Returns:
            Dict with keys: results (matching topic data), query, topics_found.
        """
        logger.debug("Searching knowledge base: '%s'", query)
        query_tokens = self._tokenize(query)
        results: Dict[str, Any] = {}

        for topic_name, topic_data in self._kb.items():
            if self._matches_topic(query_tokens, topic_data):
                results[topic_name] = topic_data

        logger.debug("Knowledge base matched %d topics", len(results))
        return {
            "results": results,
            "query": query,
            "topics_found": list(results.keys()),
        }
