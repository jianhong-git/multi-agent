"""Analyst agent — executes concurrent research using available tools."""
import asyncio
from typing import List

from src.models.messages import AnalystResponse, AnalystTask, Citation
from src.tools.internet_search import InternetSearchTool
from src.tools.knowledge_store import KnowledgeStoreTool
from src.utils import setup_logger

logger = setup_logger(__name__)


class AnalystAgent:
    """Conducts financial research by querying the internet and knowledge base concurrently."""

    def __init__(
        self,
        internet_tool: InternetSearchTool,
        knowledge_tool: KnowledgeStoreTool,
    ) -> None:
        self.internet_tool = internet_tool
        self.knowledge_tool = knowledge_tool

    async def research(self, task: AnalystTask) -> AnalystResponse:
        """Execute all search queries concurrently and aggregate results.

        Args:
            task: The AnalystTask containing search queries.

        Returns:
            AnalystResponse with aggregated results and citations.
        """
        if not task.search_queries:
            logger.warning("AnalystAgent received task with no search queries")
            return AnalystResponse(
                internet_results=[],
                knowledge_base_results={},
                sources_count=0,
                queries_executed=0,
                citations=[],
            )

        logger.info(
            "AnalystAgent executing %d queries concurrently", len(task.search_queries)
        )

        # Build coroutines for every query × both tools
        internet_coros = [self.internet_tool.execute(q) for q in task.search_queries]
        knowledge_coros = [self.knowledge_tool.execute(q) for q in task.search_queries]

        # Run all tasks concurrently
        all_results = await asyncio.gather(
            *internet_coros, *knowledge_coros, return_exceptions=True
        )

        n_queries = len(task.search_queries)
        internet_raw = all_results[:n_queries]
        knowledge_raw = all_results[n_queries:]

        # Aggregate internet results
        internet_results = []
        citations: List[Citation] = []

        for res in internet_raw:
            if isinstance(res, Exception):
                logger.error("Internet tool raised exception: %s", res)
                continue
            for item in res.get("results", []):
                internet_results.append(item)
                if item.get("url"):
                    citations.append(
                        Citation(
                            title=item.get("title", "Web Result"),
                            source_type="web",
                            url=item.get("url", ""),
                            relevance=0.7,
                            snippet=item.get("snippet", "")[:200],
                        )
                    )

        # Aggregate knowledge base results
        kb_merged: dict = {}
        for res in knowledge_raw:
            if isinstance(res, Exception):
                logger.error("Knowledge tool raised exception: %s", res)
                continue
            for topic, data in res.get("results", {}).items():
                if topic not in kb_merged:
                    kb_merged[topic] = data
                    citations.append(
                        Citation(
                            title=topic.replace("_", " ").title(),
                            source_type="knowledge_base",
                            url=f"kb://{topic}",
                            relevance=1.0,
                            snippet=str(data.get("content", ""))[:200],
                        )
                    )

        response = AnalystResponse(
            internet_results=internet_results,
            knowledge_base_results=kb_merged,
            sources_count=len(internet_results) + len(kb_merged),
            queries_executed=n_queries,
            citations=citations,
        )
        logger.info(
            "AnalystAgent completed: %d internet results, %d KB topics, %d citations",
            len(internet_results),
            len(kb_merged),
            len(citations),
        )
        return response
