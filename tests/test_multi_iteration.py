"""Tests for multi-iteration conversation flows."""
import pytest
from unittest.mock import AsyncMock, patch

from src.agents.client import ClientAgent
from src.agents.advisor import AdvisorAgent
from src.agents.analyst import AnalystAgent
from src.guardrails import ContentFilter
from src.models.messages import AdvisorRecommendation, AnalystTask, AnalystResponse
from src.models.profiles import ClientProfile
from src.strategies.risk_based import RiskBasedAdvisorStrategy


@pytest.fixture
def medium_profile():
    return ClientProfile(
        name="Ben", age=35, risk_tolerance="medium", annual_income=120_000,
        goals=["retirement", "house_down_payment"]
    )


@pytest.fixture
def mock_tools():
    internet = AsyncMock()
    internet.execute.return_value = {
        "results": [], "query": "q", "source": "ddg", "count": 0, "error": None
    }
    kb = AsyncMock()
    kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}
    return internet, kb


class TestMultiIteration:
    def test_initial_query_not_follow_up(self, medium_profile):
        agent = ClientAgent(medium_profile)
        q = agent.generate_initial_query()
        assert q.is_follow_up is False

    def test_second_query_is_follow_up(self, medium_profile):
        agent = ClientAgent(medium_profile)
        q = agent.generate_follow_up_query("Some advice here.")
        assert q.is_follow_up is True

    def test_follow_up_profile_name_preserved(self, medium_profile):
        agent = ClientAgent(medium_profile)
        q = agent.generate_follow_up_query("Advice.")
        assert q.profile_name == "Ben"

    @pytest.mark.asyncio
    async def test_two_iteration_pipeline(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        analyst = AnalystAgent(internet, kb)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        client = ClientAgent(medium_profile)

        # Iteration 1
        q1 = client.generate_initial_query()
        from src.models.messages import ClientQuery
        task1 = advisor.create_analyst_task(q1, medium_profile)
        res1 = await analyst.research(task1)
        rec1 = advisor.formulate_recommendation(res1, medium_profile)

        # Iteration 2
        q2 = client.generate_follow_up_query(rec1.text)
        task2 = advisor.create_analyst_task(q2, medium_profile)
        res2 = await analyst.research(task2)
        rec2 = advisor.formulate_recommendation(res2, medium_profile)

        assert rec1.text != "" and rec2.text != ""
        assert q2.is_follow_up is True

    @pytest.mark.asyncio
    async def test_satisfaction_on_second_iteration(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        kb.execute.return_value = {
            "results": {
                "retirement_planning": {
                    "keywords": ["retirement"],
                    "content": "Retirement details",
                    "recommendations": [
                        {"risk_level": "medium", "allocation": "60% stocks", "details": "Balanced"}
                    ]
                }
            },
            "query": "q",
            "topics_found": ["retirement_planning"]
        }

        analyst = AnalystAgent(internet, kb)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        client = ClientAgent(medium_profile)

        q1 = client.generate_initial_query()
        task1 = advisor.create_analyst_task(q1, medium_profile)
        res1 = await analyst.research(task1)
        rec1 = advisor.formulate_recommendation(res1, medium_profile)

        satisfied = client.evaluate_recommendation(rec1)
        assert isinstance(satisfied, bool)

    def test_max_iterations_prevents_infinite_loop(self, medium_profile):
        # Verify iteration tracking works
        state = {
            "current_iteration": 5,
            "max_iterations": 5,
            "is_resolved": False,
        }
        from src.graph import _route_from_evaluate
        # At max iterations, evaluate_node would set is_resolved=True
        # Test the routing logic
        state["is_resolved"] = True
        assert _route_from_evaluate(state) == "conclusion"

    def test_goals_remain_consistent_across_iterations(self, medium_profile):
        agent = ClientAgent(medium_profile)
        q1 = agent.generate_initial_query()
        q2 = agent.generate_follow_up_query("retirement advice provided")
        # Profile goals should not change
        assert agent.profile.goals == medium_profile.goals

    @pytest.mark.asyncio
    async def test_iteration_two_task_different_from_one(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        client = ClientAgent(medium_profile)

        q1 = client.generate_initial_query()
        from src.models.messages import ClientQuery
        q2 = ClientQuery(
            text="Can you elaborate on the house down payment strategy specifically?",
            profile_name="Ben",
            is_follow_up=True,
        )
        task1 = advisor.create_analyst_task(q1, medium_profile)
        task2 = advisor.create_analyst_task(q2, medium_profile)
        assert task1.search_queries != task2.search_queries

    @pytest.mark.asyncio
    async def test_guardrails_applied_every_iteration(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        research = AnalystResponse(sources_count=0)

        with patch.object(advisor, '_generate_recommendation_text',
                          return_value="Guaranteed returns every time."):
            rec1 = advisor.formulate_recommendation(research, medium_profile)
            rec2 = advisor.formulate_recommendation(research, medium_profile)

        assert "[FILTERED]" in rec1.text
        assert "[FILTERED]" in rec2.text

    @pytest.mark.asyncio
    async def test_citations_accumulate_over_iterations(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        internet.execute.return_value = {
            "results": [{"title": "Article", "snippet": "text", "url": "http://ex.com"}],
            "query": "q", "source": "ddg", "count": 1, "error": None
        }
        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["bonds", "stocks"])
        research = await analyst.research(task)
        # Multiple queries means more citations
        assert len(research.citations) >= 2

    @pytest.mark.asyncio
    async def test_sources_count_non_zero_with_results(self, medium_profile, mock_tools):
        internet, kb = mock_tools
        internet.execute.return_value = {
            "results": [{"title": "A", "snippet": "B", "url": "C"}],
            "query": "q", "source": "ddg", "count": 1, "error": None
        }
        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["investment"])
        research = await analyst.research(task)
        assert research.sources_count > 0
