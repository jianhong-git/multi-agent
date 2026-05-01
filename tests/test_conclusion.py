"""Tests for ConversationConclusion generation."""
import pytest
from unittest.mock import AsyncMock, patch

from src.agents.advisor import AdvisorAgent
from src.guardrails import ContentFilter
from src.models.messages import AdvisorRecommendation, AnalystResponse, ConversationConclusion
from src.models.profiles import ClientProfile
from src.strategies.risk_based import RiskBasedAdvisorStrategy
from src.graph import conclusion_node


@pytest.fixture
def full_state():
    profile = ClientProfile(
        name="Carol", age=55, risk_tolerance="low", annual_income=85_000,
        goals=["retirement", "capital_preservation"]
    )
    rec = AdvisorRecommendation(
        text="Focus on retirement and capital preservation with bonds.",
        risk_level="low",
    )
    return {
        "conversation_history": [
            {"role": "client", "content": "I need retirement advice.", "iteration": 1},
            {"role": "advisor", "content": "Focus on bonds for retirement.", "iteration": 1, "guardrail_violations": []},
        ],
        "client_profile": profile,
        "current_query": None,
        "current_task": None,
        "research_data": AnalystResponse(sources_count=3),
        "current_recommendation": rec,
        "conclusion": None,
        "is_resolved": True,
        "current_iteration": 2,
        "max_iterations": 5,
        "interactive_mode": False,
        "hitl_enabled": False,
        "no_follow_ups": False,
        "error_message": None,
    }


class TestConclusionNode:
    @pytest.mark.asyncio
    async def test_conclusion_generated(self, full_state, capsys):
        result = await conclusion_node(full_state)
        assert result["conclusion"] is not None
        assert isinstance(result["conclusion"], ConversationConclusion)

    @pytest.mark.asyncio
    async def test_client_summary_includes_name(self, full_state, capsys):
        result = await conclusion_node(full_state)
        assert "Carol" in result["conclusion"].client_summary

    @pytest.mark.asyncio
    async def test_conversation_overview_has_iterations(self, full_state, capsys):
        result = await conclusion_node(full_state)
        overview = result["conclusion"].conversation_overview
        assert "total_iterations" in overview

    @pytest.mark.asyncio
    async def test_next_steps_not_empty(self, full_state, capsys):
        result = await conclusion_node(full_state)
        assert len(result["conclusion"].next_steps) > 0

    @pytest.mark.asyncio
    async def test_agent_collaboration_described(self, full_state, capsys):
        result = await conclusion_node(full_state)
        collab = result["conclusion"].agent_collaboration
        assert "agent" in collab.lower() or "advisor" in collab.lower()

    @pytest.mark.asyncio
    async def test_resolution_metrics_present(self, full_state, capsys):
        result = await conclusion_node(full_state)
        metrics = result["conclusion"].resolution_metrics
        assert "goals_addressed" in metrics
        assert "iterations_used" in metrics

    @pytest.mark.asyncio
    async def test_iteration_details_populated(self, full_state, capsys):
        result = await conclusion_node(full_state)
        assert isinstance(result["conclusion"].iteration_details, list)

    @pytest.mark.asyncio
    async def test_final_recommendations_present(self, full_state, capsys):
        result = await conclusion_node(full_state)
        assert len(result["conclusion"].final_recommendations) > 0

    @pytest.mark.asyncio
    async def test_empty_history_handled(self, full_state, capsys):
        full_state["conversation_history"] = []
        result = await conclusion_node(full_state)
        assert result["conclusion"] is not None

    @pytest.mark.asyncio
    async def test_no_recommendation_handled(self, full_state, capsys):
        full_state["current_recommendation"] = None
        result = await conclusion_node(full_state)
        assert result["conclusion"] is not None
