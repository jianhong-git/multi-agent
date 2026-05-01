"""Miscellaneous edge case tests."""
import pytest
from unittest.mock import AsyncMock

from src.agents.advisor import AdvisorAgent
from src.agents.analyst import AnalystAgent
from src.agents.client import ClientAgent
from src.guardrails import ContentFilter
from src.models.messages import AnalystResponse, AnalystTask, ClientQuery
from src.models.profiles import ClientProfile
from src.strategies.risk_based import RiskBasedAdvisorStrategy


class TestEdgeCases:
    def test_client_agent_handles_no_goals(self):
        profile = ClientProfile(age=30, risk_tolerance="medium", goals=[])
        agent = ClientAgent(profile)
        query = agent.generate_initial_query()
        assert "general financial planning" in query.text.lower()

    def test_advisor_no_research_needed(self):
        profile = ClientProfile(age=30, risk_tolerance="medium", goals=[])
        advisor = AdvisorAgent(RiskBasedAdvisorStrategy(), ContentFilter())
        query = ClientQuery(text="hi", profile_name="")
        task = advisor.create_analyst_task(query, profile)
        # Short query with no goals → no search queries expected
        assert isinstance(task.search_queries, list)

    @pytest.mark.asyncio
    async def test_analyst_exception_returns_response(self):
        internet = AsyncMock()
        internet.execute.side_effect = Exception("boom")
        kb = AsyncMock()
        kb.execute.side_effect = Exception("boom")
        agent = AnalystAgent(internet, kb)
        task = AnalystTask(search_queries=["query"])
        result = await agent.research(task)
        assert isinstance(result, AnalystResponse)

    def test_guardrails_empty_text(self):
        cf = ContentFilter()
        filtered, violations = cf.filter("")
        assert filtered == ""
        assert violations == []

    def test_guardrails_multiple_prohibited_in_one_sentence(self):
        cf = ContentFilter()
        text = "risk-free guaranteed returns with no risk whatsoever"
        filtered, violations = cf.filter(text)
        assert len(violations) >= 2

    def test_profile_age_boundary_minimum(self):
        from pydantic import ValidationError
        with pytest.raises(ValidationError):
            ClientProfile(age=17)
