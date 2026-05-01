"""Internet search tool using DuckDuckGo (no API key required)."""
import asyncio
from typing import Any, Dict, List

from src.utils import setup_logger

logger = setup_logger(__name__)


class InternetSearchTool:
    """Executes web searches via DuckDuckGo with a hard 2-second timeout."""

    def __init__(self, max_results: int = 5, timeout: float = 2.0) -> None:
        self.max_results = max_results
        self.timeout = timeout

    # ------------------------------------------------------------------
    # Sync helper (runs in a thread executor to keep the event loop free)
    # ------------------------------------------------------------------

    def _search_sync(self, query: str) -> List[Dict[str, str]]:
        """Run a blocking DuckDuckGo text search and return raw results."""
        try:
            from ddgs import DDGS

            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.max_results):
                    results.append(
                        {
                            "title": r.get("title", ""),
                            "snippet": r.get("body", ""),
                            "url": r.get("href", ""),
                        }
                    )
            return results
        except Exception as exc:  # pragma: no cover – network errors
            logger.warning("DuckDuckGo search failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def execute(self, query: str) -> Dict[str, Any]:
        """Perform an async internet search with a 2-second timeout.

        Args:
            query: The search query string.

        Returns:
            Dict with keys: results, query, source, count, error.
        """
        logger.debug("Searching internet: '%s'", query)
        try:
            loop = asyncio.get_running_loop()
            raw = await asyncio.wait_for(
                loop.run_in_executor(None, self._search_sync, query),
                timeout=self.timeout,
            )
            logger.debug("Internet search returned %d results", len(raw))
            return {
                "results": raw,
                "query": query,
                "source": "duckduckgo",
                "count": len(raw),
                "error": None,
            }
        except asyncio.TimeoutError:
            logger.warning("Internet search timed out for query: '%s'", query)
            return {
                "results": [],
                "query": query,
                "source": "duckduckgo",
                "count": 0,
                "error": "timeout",
            }
        except Exception as exc:
            logger.error("Internet search error: %s", exc)
            return {
                "results": [],
                "query": query,
                "source": "duckduckgo",
                "count": 0,
                "error": str(exc),
            }
