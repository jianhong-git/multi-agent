"""Tests for Pydantic models and TypedDict state."""
import pytest
from datetime import datetime, timezone
from pydantic import ValidationError

from src.models.profiles import ClientProfile
from src.models.messages import (
    BaseMessage,
    ClientQuery,
    AnalystTask,
    Citation,
    AnalystResponse,
    AdvisorRecommendation,
    ConversationConclusion,
)


# ---------------------------------------------------------------------------
# ClientProfile tests
# ---------------------------------------------------------------------------

class TestClientProfile:
    def test_basic_creation(self):
        p = ClientProfile(name="Alice", age=40, risk_tolerance="medium", annual_income=100_000)
        assert p.name == "Alice"
        assert p.age == 40
        assert p.risk_tolerance == "medium"

    def test_risk_tolerance_normalised_to_lowercase(self):
        p = ClientProfile(risk_tolerance="HIGH")
        assert p.risk_tolerance == "high"

    def test_invalid_risk_tolerance_raises(self):
        with pytest.raises(ValidationError):
            ClientProfile(risk_tolerance="extreme")

    def test_total_assets_property(self):
        p = ClientProfile(current_assets={"401k": 50_000, "savings": 10_000})
        assert p.total_assets == 60_000

    def test_investment_horizon_auto_set(self):
        p = ClientProfile(age=35)
        assert p.investment_horizon_years == 30

    def test_investment_horizon_explicit(self):
        p = ClientProfile(age=35, investment_horizon_years=20)
        assert p.investment_horizon_years == 20

    def test_goals_stripped_and_lowercased(self):
        p = ClientProfile(goals=["  Retirement ", "WEALTH_BUILDING"])
        assert "retirement" in p.goals
        assert "wealth_building" in p.goals

    def test_profile_summary_string(self):
        p = ClientProfile(name="Bob", age=45, risk_tolerance="low", annual_income=80_000)
        summary = p.profile_summary
        assert "Bob" in summary
        assert "45" in summary
        assert "low" in summary

    def test_age_bounds(self):
        with pytest.raises(ValidationError):
            ClientProfile(age=17)
        with pytest.raises(ValidationError):
            ClientProfile(age=121)


# ---------------------------------------------------------------------------
# Message model tests
# ---------------------------------------------------------------------------

class TestClientQuery:
    def test_valid_query(self):
        q = ClientQuery(text="Help me plan my retirement", profile_name="Alice")
        assert q.text == "Help me plan my retirement"
        assert q.is_follow_up is False

    def test_empty_text_raises(self):
        with pytest.raises(ValidationError):
            ClientQuery(text="   ")

    def test_timestamp_is_utc(self):
        q = ClientQuery(text="Test query")
        assert q.timestamp.tzinfo is not None


class TestAnalystTask:
    def test_queries_stripped(self):
        t = AnalystTask(search_queries=["  query one  ", "query two  "])
        assert t.search_queries == ["query one", "query two"]

    def test_empty_query_filtered(self):
        t = AnalystTask(search_queries=["valid", "", "  "])
        assert t.search_queries == ["valid"]


class TestCitation:
    def test_relevance_bounds(self):
        with pytest.raises(ValidationError):
            Citation(relevance=1.5)
        with pytest.raises(ValidationError):
            Citation(relevance=-0.1)

    def test_valid_citation(self):
        c = Citation(title="Article", source_type="web", url="https://example.com", relevance=0.8)
        assert c.relevance == 0.8


class TestAnalystResponse:
    def test_sources_count_auto_computed(self):
        resp = AnalystResponse(
            internet_results=[{"title": "a"}, {"title": "b"}],
            knowledge_base_results={"topic1": {}},
        )
        assert resp.sources_count == 3

    def test_explicit_sources_count(self):
        resp = AnalystResponse(sources_count=10)
        assert resp.sources_count == 10


class TestConversationConclusion:
    def test_default_fields(self):
        c = ConversationConclusion()
        assert c.final_recommendations == []
        assert c.next_steps == []
        assert c.iteration_details == []
