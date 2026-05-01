"""Tests for LangGraph node functions."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.models.messages import (
    AdvisorRecommendation,
    AnalystResponse,
    AnalystTask,
    ClientQuery,
)
from src.models.profiles import ClientProfile
from src.graph import (
    client_query_node,
    advisor_task_node,
    analyst_research_node,
    advisor_respond_node,
    evaluate_node,
    conclusion_node,
    _route_from_client_query,
    _route_from_evaluate,
    build_graph,
)


@pytest.fixture
def base_state():
    return {
        "conversation_history": [],
        "client_profile": ClientProfile(
            name="Ben", age=35, risk_tolerance="medium", annual_income=120_000,
            goals=["retirement", "house_down_payment"]
        ),
        "current_query": None,
        "current_task": None,
        "research_data": None,
        "current_recommendation": None,
        "conclusion": None,
        "is_resolved": False,
        "current_iteration": 1,
        "max_iterations": 5,
        "interactive_mode": False,
        "hitl_enabled": False,
        "no_follow_ups": False,
        "error_message": None,
    }


class TestClientQueryNode:
    @pytest.mark.asyncio
    async def test_generates_initial_query(self, base_state):
        result = await client_query_node(base_state)
        assert "current_query" in result
        assert isinstance(result["current_query"], ClientQuery)

    @pytest.mark.asyncio
    async def test_first_query_not_follow_up(self, base_state):
        result = await client_query_node(base_state)
        assert result["current_query"].is_follow_up is False

    @pytest.mark.asyncio
    async def test_adds_to_history(self, base_state):
        result = await client_query_node(base_state)
        assert len(result["conversation_history"]) == 1

    @pytest.mark.asyncio
    async def test_no_follow_ups_resolves(self, base_state):
        base_state["current_iteration"] = 2
        base_state["no_follow_ups"] = True
        result = await client_query_node(base_state)
        assert result["is_resolved"] is True

    @pytest.mark.asyncio
    async def test_follow_up_on_second_iteration(self, base_state):
        base_state["current_iteration"] = 2
        base_state["current_recommendation"] = AdvisorRecommendation(
            text="Focus on retirement bonds and capital preservation."
        )
        result = await client_query_node(base_state)
        if "current_query" in result:
            assert result["current_query"].is_follow_up is True


class TestAdvisorTaskNode:
    @pytest.mark.asyncio
    async def test_returns_analyst_task(self, base_state):
        base_state["current_query"] = ClientQuery(
            text="I need financial advice", profile_name="Ben"
        )
        result = await advisor_task_node(base_state)
        assert isinstance(result["current_task"], AnalystTask)

    @pytest.mark.asyncio
    async def test_task_has_search_queries(self, base_state):
        base_state["current_query"] = ClientQuery(
            text="Retirement and house planning", profile_name="Ben"
        )
        result = await advisor_task_node(base_state)
        assert len(result["current_task"].search_queries) > 0


class TestAnalystResearchNode:
    @pytest.mark.asyncio
    async def test_returns_research_data(self, base_state):
        base_state["current_task"] = AnalystTask(search_queries=["test"])
        with patch("src.graph.InternetSearchTool") as MockInternet, \
             patch("src.graph.KnowledgeStoreTool") as MockKB:
            mock_internet_instance = AsyncMock()
            mock_internet_instance.execute.return_value = {
                "results": [], "query": "q", "source": "ddg", "count": 0, "error": None
            }
            MockInternet.return_value = mock_internet_instance
            mock_kb_instance = AsyncMock()
            mock_kb_instance.execute.return_value = {
                "results": {}, "query": "q", "topics_found": []
            }
            MockKB.return_value = mock_kb_instance
            result = await analyst_research_node(base_state)
        assert isinstance(result["research_data"], AnalystResponse)


class TestAdvisorRespondNode:
    @pytest.mark.asyncio
    async def test_returns_recommendation(self, base_state, capsys):
        base_state["research_data"] = AnalystResponse(sources_count=0)
        result = await advisor_respond_node(base_state)
        assert isinstance(result["current_recommendation"], AdvisorRecommendation)

    @pytest.mark.asyncio
    async def test_adds_to_history(self, base_state, capsys):
        base_state["research_data"] = AnalystResponse(sources_count=0)
        result = await advisor_respond_node(base_state)
        assert len(result["conversation_history"]) == 1


class TestEvaluateNode:
    @pytest.mark.asyncio
    async def test_increments_iteration(self, base_state):
        base_state["current_recommendation"] = AdvisorRecommendation(
            text="Retirement and preservation advice."
        )
        result = await evaluate_node(base_state)
        assert result["current_iteration"] == 2

    @pytest.mark.asyncio
    async def test_max_iterations_resolves(self, base_state):
        base_state["current_iteration"] = 5
        base_state["max_iterations"] = 5
        result = await evaluate_node(base_state)
        assert result["is_resolved"] is True

    @pytest.mark.asyncio
    async def test_interactive_never_auto_satisfied(self, base_state):
        base_state["interactive_mode"] = True
        base_state["current_recommendation"] = AdvisorRecommendation(
            text="Retirement and house down payment advice."
        )
        result = await evaluate_node(base_state)
        assert result["is_resolved"] is False


class TestConclusionNode:
    @pytest.mark.asyncio
    async def test_generates_conclusion(self, base_state, capsys):
        result = await conclusion_node(base_state)
        assert result["conclusion"] is not None

    @pytest.mark.asyncio
    async def test_conclusion_has_summary(self, base_state, capsys):
        result = await conclusion_node(base_state)
        assert len(result["conclusion"].client_summary) > 0


class TestRouting:
    def test_route_client_query_resolved(self, base_state):
        base_state["is_resolved"] = True
        assert _route_from_client_query(base_state) == "conclusion"

    def test_route_client_query_unresolved(self, base_state):
        base_state["is_resolved"] = False
        assert _route_from_client_query(base_state) == "advisor_task"

    def test_route_evaluate_resolved(self, base_state):
        base_state["is_resolved"] = True
        assert _route_from_evaluate(base_state) == "conclusion"

    def test_route_evaluate_unresolved(self, base_state):
        base_state["is_resolved"] = False
        assert _route_from_evaluate(base_state) == "client_query"


class TestBuildGraph:
    def test_graph_compiles(self):
        graph = build_graph()
        assert graph is not None

    def test_graph_hitl_variant(self):
        graph = build_graph(hitl_enabled=True)
        assert graph is not None
