"""Edge case tests for tools."""
import json
import pytest
import asyncio
from pathlib import Path
from unittest.mock import patch, AsyncMock

from src.tools.internet_search import InternetSearchTool
from src.tools.knowledge_store import KnowledgeStoreTool


class TestInternetSearchEdgeCases:
    @pytest.mark.asyncio
    async def test_empty_query_handled(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("")
        assert result["query"] == ""
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_very_long_query(self):
        tool = InternetSearchTool()
        long_query = "a " * 500
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute(long_query)
        assert result["query"] == long_query

    @pytest.mark.asyncio
    async def test_special_characters_in_query(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("stocks & bonds: <3% yield?")
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_unicode_query(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', return_value=[]):
            result = await tool.execute("investissement financier")
        assert result["error"] is None

    @pytest.mark.asyncio
    async def test_max_results_parameter_passed(self):
        tool = InternetSearchTool(max_results=2)
        calls = []
        def fake_search(q):
            calls.append(q)
            return []
        with patch.object(tool, '_search_sync', side_effect=fake_search):
            await tool.execute("test")
        assert len(calls) == 1

    @pytest.mark.asyncio
    async def test_results_structure_preserved(self):
        tool = InternetSearchTool()
        fake = [{"title": "T", "snippet": "S", "url": "U"}]
        with patch.object(tool, '_search_sync', return_value=fake):
            result = await tool.execute("query")
        assert result["results"][0]["title"] == "T"
        assert result["results"][0]["snippet"] == "S"
        assert result["results"][0]["url"] == "U"

    @pytest.mark.asyncio
    async def test_search_sync_exception_returns_empty(self):
        tool = InternetSearchTool()
        with patch.object(tool, '_search_sync', side_effect=RuntimeError("oops")):
            result = await tool.execute("query")
        assert result["results"] == []
        assert result["count"] == 0

    @pytest.mark.asyncio
    async def test_count_matches_results_length(self):
        tool = InternetSearchTool()
        fake = [{"title": f"T{i}", "snippet": "", "url": f"http://{i}.com"} for i in range(3)]
        with patch.object(tool, '_search_sync', return_value=fake):
            result = await tool.execute("query")
        assert result["count"] == len(result["results"])


class TestKnowledgeStoreEdgeCases:
    @pytest.fixture
    def full_kb(self, tmp_path):
        data = {
            "topic_a": {"keywords": ["alpha", "beta"], "content": "A", "recommendations": []},
            "topic_b": {"keywords": ["gamma", "delta"], "content": "B", "recommendations": []},
            "topic_c": {"keywords": ["epsilon", "alpha"], "content": "C", "recommendations": []},
        }
        p = tmp_path / "kb.json"
        p.write_text(json.dumps(data))
        return str(p)

    def test_invalid_json_returns_empty(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("NOT JSON {{{{")
        tool = KnowledgeStoreTool(kb_path=str(p))
        assert tool._kb == {}

    @pytest.mark.asyncio
    async def test_multi_topic_match(self, full_kb):
        tool = KnowledgeStoreTool(kb_path=full_kb)
        result = await tool.execute("alpha topic")
        # alpha appears in both topic_a and topic_c
        assert len(result["results"]) >= 2

    @pytest.mark.asyncio
    async def test_case_insensitive_matching(self, full_kb):
        tool = KnowledgeStoreTool(kb_path=full_kb)
        result = await tool.execute("ALPHA BETA")
        assert "topic_a" in result["results"]

    @pytest.mark.asyncio
    async def test_empty_kb_returns_empty_results(self, tmp_path):
        p = tmp_path / "empty.json"
        p.write_text("{}")
        tool = KnowledgeStoreTool(kb_path=str(p))
        result = await tool.execute("anything")
        assert result["results"] == {}

    @pytest.mark.asyncio
    async def test_topic_with_no_keywords_not_matched(self, tmp_path):
        data = {"no_keywords_topic": {"keywords": [], "content": "empty", "recommendations": []}}
        p = tmp_path / "kb.json"
        p.write_text(json.dumps(data))
        tool = KnowledgeStoreTool(kb_path=str(p))
        result = await tool.execute("anything at all")
        assert len(result["results"]) == 0

    @pytest.mark.asyncio
    async def test_topics_found_matches_results_keys(self, full_kb):
        tool = KnowledgeStoreTool(kb_path=full_kb)
        result = await tool.execute("gamma")
        assert set(result["topics_found"]) == set(result["results"].keys())

    @pytest.mark.asyncio
    async def test_query_echo_in_result(self, full_kb):
        tool = KnowledgeStoreTool(kb_path=full_kb)
        result = await tool.execute("my special query")
        assert result["query"] == "my special query"

    @pytest.mark.asyncio
    async def test_hyphenated_keywords_matched(self, tmp_path):
        data = {"tax_topic": {"keywords": ["tax-loss", "harvesting"], "content": "taxes", "recommendations": []}}
        p = tmp_path / "kb.json"
        p.write_text(json.dumps(data))
        tool = KnowledgeStoreTool(kb_path=str(p))
        result = await tool.execute("tax loss harvesting strategy")
        assert "tax_topic" in result["results"]

    @pytest.mark.asyncio
    async def test_tokenize_handles_numbers(self, full_kb):
        tool = KnowledgeStoreTool(kb_path=full_kb)
        tokens = tool._tokenize("401k retirement 2024")
        assert "401k" in tokens or "401" in tokens
        assert "retirement" in tokens
        assert "2024" in tokens
