"""Advisor agent — orchestrates research, formulates recommendations, and applies guardrails."""
from typing import Dict, List

from src.guardrails import ContentFilter
from src.models.messages import (
    AdvisorRecommendation,
    AnalystResponse,
    AnalystTask,
    ClientQuery,
)
from src.models.profiles import ClientProfile
from src.strategies.base import AdvisorStrategy
from src.utils import setup_logger

logger = setup_logger(__name__)


class AdvisorAgent:
    """Orchestrates the advisory workflow.
    
    Responsibilities:
    - Convert client queries into analyst tasks (via strategy)
    - Formulate personalised recommendations from research
    - Apply content guardrails before returning recommendations
    """

    def __init__(
        self,
        strategy: AdvisorStrategy,
        guardrails: ContentFilter,
    ) -> None:
        self.strategy = strategy
        self.guardrails = guardrails

    # ------------------------------------------------------------------
    # Task creation
    # ------------------------------------------------------------------

    def create_analyst_task(
        self, query: ClientQuery, profile: ClientProfile
    ) -> AnalystTask:
        """Build an AnalystTask from the client query using the injected strategy."""
        if not self.strategy.should_request_research(query.text, profile):
            logger.info("Strategy decided no research needed for this query")
            return AnalystTask(search_queries=[], context=query.text)

        queries = self.strategy.extract_search_queries(query.text, profile)
        logger.info("AdvisorAgent created task with %d search queries", len(queries))
        return AnalystTask(
            search_queries=queries,
            context=query.text,
            priority="high" if not query.is_follow_up else "normal",
        )

    # ------------------------------------------------------------------
    # Recommendation formulation
    # ------------------------------------------------------------------

    def formulate_recommendation(
        self,
        research: AnalystResponse,
        profile: ClientProfile,
    ) -> AdvisorRecommendation:
        """Build a recommendation from research and apply guardrails.

        The guardrail filter is applied BEFORE the recommendation is returned.
        """
        raw_text = self._generate_recommendation_text(research, profile)

        # Apply guardrails
        filtered_text, violations = self.guardrails.filter(raw_text)
        if violations:
            logger.warning(
                "Guardrails triggered %d violation(s) for '%s': %s",
                len(violations),
                profile.name,
                violations,
            )

        rec = AdvisorRecommendation(
            text=filtered_text,
            based_on_research=research.sources_count > 0,
            guardrail_violations=violations,
            citations=research.citations[:10],  # cap citations
            risk_level=profile.risk_tolerance,
            confidence=0.9 if research.sources_count > 3 else 0.7,
        )
        logger.info(
            "AdvisorAgent formulated recommendation for '%s' (risk=%s, sources=%d)",
            profile.name,
            profile.risk_tolerance,
            research.sources_count,
        )
        return rec

    # ------------------------------------------------------------------
    # Private text generation helpers
    # ------------------------------------------------------------------

    def _generate_recommendation_text(
        self, research: AnalystResponse, profile: ClientProfile
    ) -> str:
        """Assemble personalised recommendation text from profile + research."""
        allocation = self._get_allocation_recommendation(profile)
        prioritised_goals = self.strategy.prioritize_goals(profile.goals, profile)
        goal_advice = self._get_goal_specific_advice(prioritised_goals, profile, research)
        kb_insights = self._extract_kb_insights(research, profile)

        lines = [
            f"## Personalised Financial Advisory Report",
            f"",
            f"**Client Profile:** {profile.name or 'Client'} | Age: {profile.age} | "
            f"Risk Tolerance: {profile.risk_tolerance.capitalize()} | "
            f"Annual Income: ${profile.annual_income:,.0f}",
            f"",
            f"### Recommended Asset Allocation",
            f"{allocation}",
            f"",
            f"### Goal-Specific Advice",
        ]
        lines.extend(goal_advice)
        if kb_insights:
            lines += ["", "### Research Insights"]
            lines.extend(kb_insights)

        lines += [
            "",
            "### Important Considerations",
            f"- Investment horizon: approximately {profile.investment_horizon_years} years",
            f"- Always diversify across asset classes to manage risk",
            f"- Rebalance your portfolio at least annually",
            f"- Consult a qualified financial advisor before making significant changes",
        ]

        return "\n".join(lines)

    def _get_allocation_recommendation(self, profile: ClientProfile) -> str:
        """Return an age- and risk-adjusted allocation recommendation."""
        risk = profile.risk_tolerance
        age = profile.age

        if risk == "low":
            stock_pct = max(20, 70 - age)
            bond_pct = 100 - stock_pct - 5
            return (
                f"**{bond_pct}% bonds/fixed income, {stock_pct}% stocks, 5% cash**\n"
                f"Focus on capital preservation with high-quality bonds, dividend stocks, "
                f"and FDIC-insured cash equivalents."
            )
        elif risk == "high":
            stock_pct = min(90, 75 + (35 - age) // 2)
            bond_pct = 100 - stock_pct - 5
            return (
                f"**{stock_pct}% stocks, {bond_pct}% bonds, 5% alternatives**\n"
                f"Aggressive growth posture with broad equity exposure including "
                f"international and small-cap, minimal fixed income."
            )
        else:  # medium
            stock_pct = max(50, 70 - age // 3)
            bond_pct = 100 - stock_pct - 5
            return (
                f"**{stock_pct}% stocks, {bond_pct}% bonds, 5% alternatives**\n"
                f"Balanced portfolio offering growth with moderate downside protection. "
                f"Consider target-date or balanced index funds."
            )

    def _get_goal_specific_advice(
        self,
        goals: List[str],
        profile: ClientProfile,
        research: AnalystResponse,
    ) -> List[str]:
        """Return a bullet-point list of advice for each prioritised goal."""
        advice_map: Dict[str, str] = {
            "retirement": (
                f"**Retirement Planning:** Maximise 401(k) contributions "
                f"(${30500 if profile.age >= 50 else 23000:,}/year limit). "
                f"{'Consider Roth conversions now while in accumulation phase.' if profile.age < 50 else 'Review Required Minimum Distributions timeline.'} "
                f"Target replacing 70-80% of pre-retirement income."
            ),
            "early_retirement": (
                f"**Early Retirement (FIRE):** With a {profile.risk_tolerance} risk profile, "
                f"target a savings rate of {'50%+' if profile.risk_tolerance == 'high' else '35-40%'} "
                f"of income. Build a portfolio of {25 * int(profile.annual_income * 0.7 / 1000)}K "
                f"(25× annual expenses) before retiring."
            ),
            "capital_preservation": (
                f"**Capital Preservation:** Allocate heavily to investment-grade bonds, "
                f"TIPS, and high-yield savings accounts. Consider a CD ladder for "
                f"predictable income. Maintain 12 months of expenses in liquid savings."
            ),
            "wealth_building": (
                f"**Wealth Building:** Invest consistently in low-cost index funds "
                f"(e.g., VTI, VXUS). Maximise tax-advantaged accounts first. "
                f"Consider real estate or REITs for additional diversification."
            ),
            "house_down_payment": (
                f"**Home Purchase:** Save 20% down payment to avoid PMI. "
                f"Keep funds in a high-yield savings account or short-term CDs. "
                f"Aim for PITI ≤ 28% of gross monthly income."
            ),
            "debt_management": (
                f"**Debt Management:** Use the avalanche method — pay off highest "
                f"interest debt first. Prioritise any debt above 7% interest rate "
                f"before investing beyond 401(k) match."
            ),
            "tax_optimization": (
                f"**Tax Optimisation:** Maximise pre-tax contributions (401k, traditional IRA). "
                f"{'Consider Roth conversions in lower-income years.' if profile.risk_tolerance != 'low' else ''} "
                f"Use tax-loss harvesting in taxable accounts."
            ),
        }

        lines = []
        for goal in goals:
            goal_lower = goal.lower()
            matched = False
            for key, text in advice_map.items():
                if key in goal_lower or goal_lower in key:
                    lines.append(f"- {text}")
                    matched = True
                    break
            if not matched:
                lines.append(
                    f"- **{goal.replace('_', ' ').title()}:** "
                    f"Focus on this goal through disciplined saving and appropriate "
                    f"investment vehicles aligned with your {profile.risk_tolerance} risk tolerance."
                )
        return lines if lines else ["- No specific goals provided — general diversification recommended."]

    def _extract_kb_insights(
        self, research: AnalystResponse, profile: ClientProfile
    ) -> List[str]:
        """Pull relevant recommendations from knowledge base results."""
        insights = []
        risk = profile.risk_tolerance
        for topic, data in research.knowledge_base_results.items():
            recs = data.get("recommendations", [])
            for rec in recs:
                if rec.get("risk_level") == risk:
                    alloc = rec.get("allocation", "")
                    details = rec.get("details", "")
                    if alloc or details:
                        insights.append(
                            f"- **{topic.replace('_', ' ').title()}** ({risk} risk): "
                            f"{alloc}. {details}"
                        )
                    break  # one recommendation per topic
        return insights[:5]  # cap at 5 KB insights
