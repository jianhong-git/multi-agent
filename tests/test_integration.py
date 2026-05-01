"""Integration tests: full agent pipeline loops."""
import pytest
from unittest.mock import AsyncMock, patch

from src.agents.advisor import AdvisorAgent
from src.agents.analyst import AnalystAgent
from src.agents.client import ClientAgent
from src.guardrails import ContentFilter
from src.models.messages import AnalystTask, AnalystResponse, ClientQuery
from src.models.profiles import ClientProfile
from src.strategies.risk_based import RiskBasedAdvisorStrategy
from src.tools.internet_search import InternetSearchTool
from src.tools.knowledge_store import KnowledgeStoreTool


@pytest.fixture
def low_profile():
    return ClientProfile(name="Carol", age=55, risk_tolerance="low", annual_income=85_000,
                         goals=["retirement", "capital_preservation"])

@pytest.fixture
def high_profile():
    return ClientProfile(name="Amy", age=28, risk_tolerance="high", annual_income=95_000,
                         goals=["wealth_building", "early_retirement"])


class TestFullPipeline:
    @pytest.mark.asyncio
    async def test_full_pipeline_low_risk(self, low_profile):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        client = ClientAgent(low_profile)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        analyst = AnalystAgent(internet, kb)

        query = client.generate_initial_query()
        task = advisor.create_analyst_task(query, low_profile)
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, low_profile)

        assert "low" in rec.text.lower() or "conservative" in rec.text.lower() or "bond" in rec.text.lower()

    @pytest.mark.asyncio
    async def test_full_pipeline_high_risk(self, high_profile):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        client = ClientAgent(high_profile)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        analyst = AnalystAgent(internet, kb)

        query = client.generate_initial_query()
        task = advisor.create_analyst_task(query, high_profile)
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, high_profile)

        assert "high" in rec.text.lower() or "aggressive" in rec.text.lower() or "stock" in rec.text.lower()

    @pytest.mark.asyncio
    async def test_advisor_creates_tasks_for_each_profile(self, low_profile, high_profile):
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        q_low = ClientQuery(text="I need advice", profile_name="Carol")
        q_high = ClientQuery(text="I need advice", profile_name="Amy")
        task_low = advisor.create_analyst_task(q_low, low_profile)
        task_high = advisor.create_analyst_task(q_high, high_profile)
        # Different risk profiles → different queries
        assert task_low.search_queries != task_high.search_queries

    @pytest.mark.asyncio
    async def test_pipeline_with_kb_data(self, low_profile):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {
            "results": {
                "retirement_planning": {
                    "keywords": ["retirement"],
                    "content": "Plan for retirement.",
                    "recommendations": [
                        {"risk_level": "low", "allocation": "70% bonds", "details": "Safe choice"},
                    ]
                }
            },
            "query": "retirement",
            "topics_found": ["retirement_planning"]
        }
        analyst = AnalystAgent(internet, kb)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())

        task = AnalystTask(search_queries=["retirement planning"])
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, low_profile)

        assert "70% bonds" in rec.text or "bond" in rec.text.lower()

    @pytest.mark.asyncio
    async def test_citations_flow_through_pipeline(self, low_profile):
        internet = AsyncMock()
        internet.execute.return_value = {
            "results": [{"title": "Bonds article", "snippet": "...", "url": "http://b.com"}],
            "query": "q", "source": "ddg", "count": 1, "error": None
        }
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        analyst = AnalystAgent(internet, kb)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())

        task = AnalystTask(search_queries=["bonds"])
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, low_profile)

        assert len(rec.citations) > 0

    @pytest.mark.asyncio
    async def test_guardrails_applied_in_pipeline(self, low_profile):
        with patch.object(AdvisorAgent, '_generate_recommendation_text',
                          return_value="This offers guaranteed returns with no risk."):
            advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
            research = AnalystResponse(sources_count=0)
            rec = advisor.formulate_recommendation(research, low_profile)
        assert "[FILTERED]" in rec.text
        assert len(rec.guardrail_violations) > 0

    @pytest.mark.asyncio
    async def test_evaluate_satisfaction_flow(self, low_profile):
        client = ClientAgent(low_profile)
        from src.models.messages import AdvisorRecommendation
        satisfied_rec = AdvisorRecommendation(
            text="Retirement planning through bonds and capital preservation strategy is key."
        )
        assert client.evaluate_recommendation(satisfied_rec) is True

    @pytest.mark.asyncio
    async def test_follow_up_generated_when_not_satisfied(self, low_profile):
        client = ClientAgent(low_profile)
        from src.models.messages import AdvisorRecommendation
        partial_rec = AdvisorRecommendation(text="Consider index funds for retirement.")
        satisfied = client.evaluate_recommendation(partial_rec)
        if not satisfied:
            follow_up = client.generate_follow_up_query(partial_rec.text)
            assert follow_up.is_follow_up is True

    @pytest.mark.asyncio
    async def test_analyst_handles_tool_exception(self, low_profile):
        internet = AsyncMock()
        internet.execute.side_effect = Exception("network failure")
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["retirement"])
        result = await analyst.research(task)
        assert isinstance(result, AnalystResponse)

    @pytest.mark.asyncio
    async def test_three_profile_recommendations_differ(self):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        profiles = [
            ClientProfile(name="Carol", age=55, risk_tolerance="low", goals=["retirement"]),
            ClientProfile(name="Ben", age=35, risk_tolerance="medium", goals=["retirement"]),
            ClientProfile(name="Amy", age=28, risk_tolerance="high", goals=["wealth_building"]),
        ]
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["financial advice"])

        recs = []
        for p in profiles:
            research = await analyst.research(task)
            rec = advisor.formulate_recommendation(research, p)
            recs.append(rec.text)

        # Each profile should have unique recommendation
        assert recs[0] != recs[1]
        assert recs[1] != recs[2]

    @pytest.mark.asyncio
    async def test_concurrent_queries_all_complete(self):
        import asyncio
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["q1", "q2", "q3"])
        result = await analyst.research(task)
        assert result.queries_executed == 3

    @pytest.mark.asyncio
    async def test_empty_goals_profile_completes(self):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        profile = ClientProfile(age=40, risk_tolerance="medium", goals=[])
        client = ClientAgent(profile)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        analyst = AnalystAgent(internet, kb)

        query = client.generate_initial_query()
        task = advisor.create_analyst_task(query, profile)
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, profile)
        satisfied = client.evaluate_recommendation(rec)
        assert satisfied is True  # no goals = trivially satisfied

    @pytest.mark.asyncio
    async def test_research_timeout_does_not_crash_pipeline(self, low_profile):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": "timeout"}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        analyst = AnalystAgent(internet, kb)
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())

        task = AnalystTask(search_queries=["bonds"])
        research = await analyst.research(task)
        rec = advisor.formulate_recommendation(research, low_profile)
        assert isinstance(rec.text, str)
        assert len(rec.text) > 0

    @pytest.mark.asyncio
    async def test_recommendation_risk_levels_correct(self):
        internet = AsyncMock()
        internet.execute.return_value = {"results": [], "query": "q", "source": "ddg", "count": 0, "error": None}
        kb = AsyncMock()
        kb.execute.return_value = {"results": {}, "query": "q", "topics_found": []}

        profiles = {
            "low": ClientProfile(risk_tolerance="low", age=55, goals=["retirement"]),
            "medium": ClientProfile(risk_tolerance="medium", age=35, goals=["retirement"]),
            "high": ClientProfile(risk_tolerance="high", age=28, goals=["wealth_building"]),
        }
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        analyst = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["advice"])

        for risk, profile in profiles.items():
            research = await analyst.research(task)
            rec = advisor.formulate_recommendation(research, profile)
            assert rec.risk_level == risk
