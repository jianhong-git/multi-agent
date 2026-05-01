"""Tests for tool implementations."""
import json
import pytest
import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch, AsyncMock

from src.tools.internet_search import InternetSearchTool
from src.tools.knowledge_store import KnowledgeStoreTool


# ---------------------------------------------------------------------------
# InternetSearchTool tests
# ---------------------------------------------------------------------------

class TestInternetSearchTool:
    def test_default_timeout_is_two_seconds(self):
        tool = InternetSearchTool()
        assert tool.timeout == 2.0

    def test_custom_max_results(self):
        tool = InternetSearchTool(max_results=3)
        assert tool.max_results == 3

    @pytest.mark.asyncio
    async def test_execute_returns_dict(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("test query")
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_execute_returns_required_keys(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("test query")
        assert all(k in result for k in ["results", "query", "source", "count", "error"])

    @pytest.mark.asyncio
    async def test_execute_returns_query_echo(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("my query")
        assert result["query"] == "my query"

    @pytest.mark.asyncio
    async def test_execute_with_results(self):
        tool = InternetSearchTool()
        fake_results = [{"title": "Art", "snippet": "snip", "url": "http://a.com"}]
        with patch.object(tool, '_search_sync', return_value=fake_results):
            result = await tool.execute("bonds")
        assert result["count"] == 1
        assert len(result["results"]) == 1

    @pytest.mark.asyncio
    async def test_timeout_returns_error(self):
        tool = InternetSearchTool(timeout=0.001)
        async def slow(*a, **kw):
            await asyncio.sleep(10)
        with patch('asyncio.get_event_loop') as mock_loop:
            mock_loop.return_value.run_in_executor = AsyncMock(side_effect=asyncio.TimeoutError)
            result = await tool.execute("slow query")
        assert result["error"] == "timeout"

    @pytest.mark.asyncio
    async def test_exception_handled_gracefully(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', side_effect=Exception("network error")):
            result = await tool.execute("bad query")
        assert result["error"] is not None
        assert result["results"] == []

    @pytest.mark.asyncio
    async def test_no_error_on_success(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("stocks")
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_source_is_duckduckgo(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("etf")
        assert result["source"] == "duckduckgo"


# ---------------------------------------------------------------------------
# KnowledgeStoreTool tests
# ---------------------------------------------------------------------------

class TestKnowledgeStoreTool:
    @pytest.fixture
    def kb_file(self, tmp_path):
        data = {
            "retirement_planning": {
                "keywords": ["retirement", "401k"],
                "content": "Retire well.",
                "recommendations": [{"risk_level": "low", "allocation": "70% bonds", "details": "..."}],
            },
            "tax_optimization": {
                "keywords": ["tax", "deduction"],
                "content": "Save on taxes.",
                "recommendations": [],
            },
        }
        p = tmp_path / "kb.json"
        p.write_text(json.dumps(data))
        return str(p)

    def test_loads_knowledge_base(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        assert len(tool._kb) == 2

    @pytest.mark.asyncio
    async def test_query_matches_retirement(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        result = await tool.execute("retirement planning options")
        assert "retirement_planning" in result["results"]

    @pytest.mark.asyncio
    async def test_query_matches_tax(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        result = await tool.execute("tax deduction strategies")
        assert "tax_optimization" in result["results"]

    @pytest.mark.asyncio
    async def test_unrelated_query_returns_empty(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        result = await tool.execute("xyzzy nonsense foobar baz")
        assert len(result["results"]) == 0

    @pytest.mark.asyncio
    async def test_result_has_required_keys(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        result = await tool.execute("retirement")
        assert all(k in result for k in ["results", "query", "topics_found"])

    @pytest.mark.asyncio
    async def test_topics_found_list(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        result = await tool.execute("retirement 401k")
        assert "retirement_planning" in result["topics_found"]

    @pytest.mark.asyncio
    async def test_missing_file_returns_empty(self, tmp_path):
        tool = KnowledgeStoreTool(kb_path=str(tmp_path / "nonexistent.json"))
        result = await tool.execute("retirement")
        assert result["results"] == {}

    def test_tokenize_extracts_words(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        tokens = tool._tokenize("Hello World, foo-bar!")
        assert "hello" in tokens
        assert "world" in tokens
        assert "foo" in tokens

    def test_matches_topic_true(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        topic = {"keywords": ["retirement", "401k"]}
        assert tool._matches_topic({"retirement"}, topic) is True

    def test_matches_topic_false(self, kb_file):
        tool = KnowledgeStoreTool(kb_path=kb_file)
        topic = {"keywords": ["retirement", "401k"]}
        assert tool._matches_topic({"crypto", "bitcoin"}, topic) is False
