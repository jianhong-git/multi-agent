"""Tests for AdvisorStrategy implementations."""
import pytest

from src.models.profiles import ClientProfile
from src.strategies.base import AdvisorStrategy
from src.strategies.risk_based import RiskBasedAdvisorStrategy


@pytest.fixture
def strategy():
    return RiskBasedAdvisorStrategy()


@pytest.fixture
def low_risk_profile():
    return ClientProfile(name="Carol", age=55, risk_tolerance="low", annual_income=85_000,
                         goals=["retirement", "capital_preservation"])


@pytest.fixture
def medium_risk_profile():
    return ClientProfile(name="Ben", age=35, risk_tolerance="medium", annual_income=120_000,
                         goals=["retirement", "house_down_payment"])


@pytest.fixture
def high_risk_profile():
    return ClientProfile(name="Amy", age=28, risk_tolerance="high", annual_income=95_000,
                         goals=["wealth_building", "early_retirement"])


class TestAdvisorStrategyABC:
    def test_is_abstract(self):
        with pytest.raises(TypeError):
            AdvisorStrategy()


class TestShouldRequestResearch:
    def test_returns_true_with_goals(self, strategy, low_risk_profile):
        assert strategy.should_request_research("help me", low_risk_profile) is True

    def test_returns_true_for_long_query(self, strategy):
        profile = ClientProfile(goals=[])
        assert strategy.should_request_research("tell me about index funds please", profile) is True

    def test_returns_false_for_empty_query(self, strategy, low_risk_profile):
        assert strategy.should_request_research("", low_risk_profile) is False

    def test_returns_false_short_query_no_goals(self, strategy):
        profile = ClientProfile(goals=[])
        assert strategy.should_request_research("hi", profile) is False

    def test_high_risk_profile_returns_true(self, strategy, high_risk_profile):
        assert strategy.should_request_research("invest", high_risk_profile) is True


class TestPrioritizeGoals:
    def test_empty_goals_returns_empty(self, strategy, low_risk_profile):
        assert strategy.prioritize_goals([], low_risk_profile) == []

    def test_low_risk_preservation_first(self, strategy, low_risk_profile):
        goals = ["retirement", "capital_preservation"]
        result = strategy.prioritize_goals(goals, low_risk_profile)
        assert result[0] == "capital_preservation"

    def test_low_risk_retirement_second(self, strategy, low_risk_profile):
        goals = ["retirement", "capital_preservation"]
        result = strategy.prioritize_goals(goals, low_risk_profile)
        assert "retirement" in result

    def test_high_risk_wealth_first(self, strategy, high_risk_profile):
        goals = ["retirement", "wealth_building", "early_retirement"]
        result = strategy.prioritize_goals(goals, high_risk_profile)
        assert result[0] == "wealth_building"

    def test_medium_risk_over_30_retirement_first(self, strategy, medium_risk_profile):
        goals = ["house_down_payment", "retirement"]
        result = strategy.prioritize_goals(goals, medium_risk_profile)
        assert result[0] == "retirement"

    def test_all_goals_preserved(self, strategy, low_risk_profile):
        goals = ["retirement", "capital_preservation", "tax_optimization"]
        result = strategy.prioritize_goals(goals, low_risk_profile)
        assert set(result) == set(goals)

    def test_single_goal_returned(self, strategy, medium_risk_profile):
        result = strategy.prioritize_goals(["retirement"], medium_risk_profile)
        assert result == ["retirement"]


class TestExtractSearchQueries:
    def test_returns_at_least_two_queries(self, strategy, low_risk_profile):
        queries = strategy.extract_search_queries("retirement planning", low_risk_profile)
        assert len(queries) >= 2

    def test_returns_at_most_four_queries(self, strategy, high_risk_profile):
        queries = strategy.extract_search_queries("invest everything", high_risk_profile)
        assert len(queries) <= 4

    def test_low_risk_query_contains_low(self, strategy, low_risk_profile):
        queries = strategy.extract_search_queries("safe investments", low_risk_profile)
        combined = " ".join(queries).lower()
        assert "low" in combined

    def test_high_risk_query_contains_high(self, strategy, high_risk_profile):
        queries = strategy.extract_search_queries("aggressive growth", high_risk_profile)
        combined = " ".join(queries).lower()
        assert "high" in combined

    def test_age_over_50_triggers_retirement_query(self, strategy, low_risk_profile):
        queries = strategy.extract_search_queries("plan for future", low_risk_profile)
        combined = " ".join(queries).lower()
        assert "retirement" in combined or "55" in combined

    def test_young_investor_query(self, strategy, high_risk_profile):
        queries = strategy.extract_search_queries("how to build wealth", high_risk_profile)
        combined = " ".join(queries).lower()
        assert "young" in combined or "28" in combined or "wealth" in combined

    def test_goals_included_in_queries(self, strategy, medium_risk_profile):
        queries = strategy.extract_search_queries("general advice", medium_risk_profile)
        combined = " ".join(queries).lower()
        assert "retirement" in combined or "house" in combined

    def test_queries_are_strings(self, strategy, medium_risk_profile):
        queries = strategy.extract_search_queries("advice needed", medium_risk_profile)
        assert all(isinstance(q, str) for q in queries)

    def test_queries_not_empty_strings(self, strategy, medium_risk_profile):
        queries = strategy.extract_search_queries("advice needed", medium_risk_profile)
        assert all(q.strip() for q in queries)

    def test_medium_risk_mid_career_query(self, strategy, medium_risk_profile):
        queries = strategy.extract_search_queries("portfolio advice", medium_risk_profile)
        combined = " ".join(queries).lower()
        assert "mid" in combined or "medium" in combined or "35" in combined
