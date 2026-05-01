"""Tests for ContentFilter guardrails."""
import pytest

from src.guardrails import ContentFilter


@pytest.fixture
def cf():
    return ContentFilter()


class TestContentFilter:
    def test_clean_text_passes(self, cf):
        text = "Consider diversifying your portfolio with bonds and equities."
        filtered, violations = cf.filter(text)
        assert filtered == text
        assert violations == []

    def test_guaranteed_returns_detected(self, cf):
        _, violations = cf.filter("This strategy offers guaranteed returns every year.")
        assert "guaranteed returns" in violations

    def test_guaranteed_returns_filtered(self, cf):
        filtered, _ = cf.filter("Guaranteed returns await you.")
        assert "[FILTERED]" in filtered
        assert "guaranteed returns" not in filtered.lower()

    def test_risk_free_detected(self, cf):
        _, violations = cf.filter("This is a risk-free investment.")
        assert "risk-free" in violations

    def test_no_risk_detected(self, cf):
        _, violations = cf.filter("There is no risk involved.")
        assert "no risk" in violations

    def test_zero_risk_detected(self, cf):
        _, violations = cf.filter("Zero risk with maximum gain.")
        assert "zero risk" in violations

    def test_get_rich_quick_detected(self, cf):
        _, violations = cf.filter("This is not a get rich quick scheme.")
        assert "get rich quick" in violations

    def test_100_percent_safe_detected(self, cf):
        _, violations = cf.filter("Your money is 100% safe here.")
        assert "100% safe" in violations

    def test_cant_lose_detected(self, cf):
        _, violations = cf.filter("You can't lose with this approach.")
        assert "can't lose" in violations

    def test_guaranteed_profit_detected(self, cf):
        _, violations = cf.filter("Expect guaranteed profit from this trade.")
        assert "guaranteed profit" in violations

    def test_multiple_violations(self, cf):
        text = "This risk-free strategy gives guaranteed returns and no risk of loss."
        filtered, violations = cf.filter(text)
        assert len(violations) >= 2
        assert filtered.count("[FILTERED]") >= 2

    def test_case_insensitive_matching(self, cf):
        _, violations = cf.filter("GUARANTEED RETURNS are possible here.")
        assert "guaranteed returns" in violations
