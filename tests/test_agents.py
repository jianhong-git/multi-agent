"""Tests for agent behaviours."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.agents.client import ClientAgent
from src.agents.advisor import AdvisorAgent
from src.agents.analyst import AnalystAgent
from src.guardrails import ContentFilter
from src.models.messages import (
    AdvisorRecommendation,
    AnalystResponse,
    AnalystTask,
    Citation,
    ClientQuery,
)
from src.models.profiles import ClientProfile
from src.strategies.risk_based import RiskBasedAdvisorStrategy


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def low_profile():
    return ClientProfile(name="Carol", age=55, risk_tolerance="low", annual_income=85_000,
                         goals=["retirement", "capital_preservation"])

@pytest.fixture
def medium_profile():
    return ClientProfile(name="Ben", age=35, risk_tolerance="medium", annual_income=120_000,
                         goals=["retirement", "house_down_payment"])

@pytest.fixture
def high_profile():
    return ClientProfile(name="Amy", age=28, risk_tolerance="high", annual_income=95_000,
                         goals=["wealth_building", "early_retirement"])

@pytest.fixture
def advisor():
    return AdvisorAgent(strategy=RiskBasedAdvisorStrategy(), guardrails=ContentFilter())

@pytest.fixture
def sample_research():
    return AnalystResponse(
        internet_results=[{"title": "Investing basics", "snippet": "...", "url": "http://a.com"}],
        knowledge_base_results={
            "retirement_planning": {
                "keywords": ["retirement"],
                "content": "Retirement info",
                "recommendations": [
                    {"risk_level": "low", "allocation": "70% bonds", "details": "Conservative"},
                    {"risk_level": "medium", "allocation": "60% stocks", "details": "Balanced"},
                    {"risk_level": "high", "allocation": "85% stocks", "details": "Aggressive"},
                ]
            }
        },
        sources_count=2,
        queries_executed=2,
    )


# ---------------------------------------------------------------------------
# ClientAgent tests
# ---------------------------------------------------------------------------

class TestClientAgent:
    def test_initial_query_contains_profile_info(self, low_profile):
        agent = ClientAgent(low_profile)
        query = agent.generate_initial_query()
        assert "Carol" in query.text
        assert "55" in query.text
        assert query.is_follow_up is False

    def test_initial_query_mentions_goals(self, medium_profile):
        agent = ClientAgent(medium_profile)
        query = agent.generate_initial_query()
        assert "retirement" in query.text.lower()

    def test_follow_up_is_marked(self, low_profile):
        agent = ClientAgent(low_profile)
        query = agent.generate_follow_up_query("Some advice was given.")
        assert query.is_follow_up is True

    def test_evaluate_satisfied_when_all_goals_mentioned(self, low_profile):
        agent = ClientAgent(low_profile)
        rec = AdvisorRecommendation(
            text="Focus on retirement savings and capital preservation strategies with bonds.",
        )
        assert agent.evaluate_recommendation(rec) is True

    def test_evaluate_not_satisfied_when_goal_missing(self, medium_profile):
        agent = ClientAgent(medium_profile)
        rec = AdvisorRecommendation(text="Consider retirement planning only.")
        # "house_down_payment" not mentioned → False
        assert agent.evaluate_recommendation(rec) is False

    def test_evaluate_empty_goals(self):
        profile = ClientProfile(goals=[])
        agent = ClientAgent(profile)
        rec = AdvisorRecommendation(text="Anything goes.")
        assert agent.evaluate_recommendation(rec) is True

    def test_follow_up_mentions_unmet_goals(self, medium_profile):
        agent = ClientAgent(medium_profile)
        query = agent.generate_follow_up_query("Here is advice about retirement.")
        assert "house" in query.text.lower() or "payment" in query.text.lower()

    def test_goal_keywords_fallback(self, low_profile):
        agent = ClientAgent(low_profile)
        kws = agent._get_goal_keywords("unknown_goal_xyz")
        assert "unknown_goal_xyz" in kws


# ---------------------------------------------------------------------------
# AdvisorAgent tests
# ---------------------------------------------------------------------------

class TestAdvisorAgent:
    def test_create_task_returns_analyst_task(self, advisor, low_profile):
        query = ClientQuery(text="I need financial advice", profile_name="Carol")
        task = advisor.create_analyst_task(query, low_profile)
        assert isinstance(task, AnalystTask)

    def test_create_task_has_queries(self, advisor, low_profile):
        query = ClientQuery(text="Retirement planning advice", profile_name="Carol")
        task = advisor.create_analyst_task(query, low_profile)
        assert len(task.search_queries) > 0

    def test_formulate_recommendation_returns_object(self, advisor, low_profile, sample_research):
        rec = advisor.formulate_recommendation(sample_research, low_profile)
        assert isinstance(rec, AdvisorRecommendation)

    def test_recommendation_mentions_risk(self, advisor, low_profile, sample_research):
        rec = advisor.formulate_recommendation(sample_research, low_profile)
        assert "low" in rec.text.lower() or "conservative" in rec.text.lower()

    def test_guardrail_violations_recorded(self, advisor, low_profile, sample_research):
        with patch.object(advisor.guardrails, 'filter', return_value=("[FILTERED]", ["guaranteed returns"])):
            rec = advisor.formulate_recommendation(sample_research, low_profile)
        assert "guaranteed returns" in rec.guardrail_violations

    def test_recommendation_based_on_research(self, advisor, medium_profile, sample_research):
        rec = advisor.formulate_recommendation(sample_research, medium_profile)
        assert rec.based_on_research is True

    def test_recommendation_no_research(self, advisor, high_profile):
        empty_research = AnalystResponse(sources_count=0)
        rec = advisor.formulate_recommendation(empty_research, high_profile)
        assert rec.based_on_research is False

    def test_allocation_differs_by_risk(self, advisor, sample_research):
        low_p = ClientProfile(risk_tolerance="low", age=55, goals=["retirement"])
        high_p = ClientProfile(risk_tolerance="high", age=28, goals=["wealth_building"])
        low_rec = advisor.formulate_recommendation(sample_research, low_p)
        high_rec = advisor.formulate_recommendation(sample_research, high_p)
        assert low_rec.text != high_rec.text


# ---------------------------------------------------------------------------
# AnalystAgent tests
# ---------------------------------------------------------------------------

class TestAnalystAgent:
    @pytest.mark.asyncio
    async def test_research_returns_response(self):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}
        agent = AnalystAgent(internet_tool=internet, knowledge_tool=kb)
        task = AnalystTask(search_queries=["test query"])
        result = await agent.research(task)
        assert isinstance(result, AnalystResponse)

    @pytest.mark.asyncio
    async def test_research_empty_task(self):
        agent = AnalystAgent(internet_tool=AsyncMock(), knowledge_tool=AsyncMock())
        task = AnalystTask(search_queries=[])
        result = await agent.research(task)
        assert result.queries_executed == 0

    @pytest.mark.asyncio
    async def test_research_aggregates_results(self):
        internet = AsyncMock()
        internet.execute.return_value = {
            "results": [{"title": "Web result", "snippet": "...", "url": "http://x.com"}],
            "query": "q", "source": "ddg", "count": 1, "error": None
        }
        kb = AsyncMock()
        kb.execute.return_value = {
            "results": {"retirement_planning": {"keywords": [], "content": "info", "recommendations": []}},
            "query": "q", "topics_found": ["retirement_planning"]
        }
        agent = AnalystAgent(internet_tool=internet, knowledge_tool=kb)
        task = AnalystTask(search_queries=["retirement"])
        result = await agent.research(task)
        assert len(result.internet_results) > 0
        assert len(result.knowledge_base_results) > 0

    @pytest.mark.asyncio
    async def test_research_creates_citations(self):
        internet = AsyncMock()
        internet.execute.return_value = {
            "results": [{"title": "Article", "snippet": "text", "url": "http://ex.com"}],
            "query": "q", "source": "ddg", "count": 1, "error": None
        }
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}
        agent = AnalystAgent(internet_tool=internet, knowledge_tool=kb)
        task = AnalystTask(search_queries=["bonds"])
        result = await agent.research(task)
        assert len(result.citations) > 0
        assert result.citations[0].source_type == "web"
