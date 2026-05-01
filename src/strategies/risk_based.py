"""Risk-based implementation of AdvisorStrategy."""
from typing import List

from src.models.profiles import ClientProfile
from src.strategies.base import AdvisorStrategy
from src.utils import setup_logger

logger = setup_logger(__name__)


class RiskBasedAdvisorStrategy(AdvisorStrategy):
    """Strategy that adapts advisor behaviour based on the client's risk profile."""

    def should_request_research(self, query: str, profile: ClientProfile) -> bool:
        """Always request research for initial queries or when the client has goals.
        
        Returns True if this is a substantive query that warrants analyst research.
        """
        if not query.strip():
            return False
        # Request research whenever the profile has goals or the query is non-trivial
        return bool(profile.goals) or len(query.split()) > 3

    def prioritize_goals(self, goals: List[str], profile: ClientProfile) -> List[str]:
        """Prioritise goals based on age and risk tolerance.
        
        Rules:
        - retirement first if age > 30
        - capital_preservation first if risk is low
        - wealth_building / early_retirement first if risk is high
        """
        if not goals:
            return []

        priority: List[str] = []
        remaining = list(goals)

        def _pop(keyword: str) -> bool:
            for i, g in enumerate(remaining):
                if keyword in g:
                    priority.append(remaining.pop(i))
                    return True
            return False

        if profile.risk_tolerance == "low":
            _pop("preservation")
            _pop("retirement")
        elif profile.risk_tolerance == "high":
            _pop("wealth")
            _pop("early_retirement")
            _pop("retirement")
        else:
            # medium
            if profile.age > 30:
                _pop("retirement")
            _pop("house")
            _pop("home")

        # append anything not yet picked
        priority.extend(remaining)
        return priority

    def extract_search_queries(self, query: str, profile: ClientProfile) -> List[str]:
        """Generate 2-4 search queries tailored to risk level, goals, and age.
        
        Produces more conservative queries for low-risk profiles and more
        aggressive, growth-oriented queries for high-risk profiles.
        """
        queries: List[str] = []
        risk = profile.risk_tolerance
        age = profile.age

        # Base query always included
        queries.append(f"{risk} risk investment strategy {query[:60]}")

        # Goal-driven queries (at most 2)
        for goal in profile.goals[:2]:
            goal_clean = goal.replace("_", " ")
            queries.append(f"{goal_clean} financial planning {risk} risk age {age}")

        # Age/horizon specific query
        if age >= 50:
            queries.append(f"retirement planning age {age} {risk} risk portfolio")
        elif age < 35:
            queries.append(f"young investor {risk} risk long term wealth building")
        else:
            queries.append(f"mid-career {risk} risk diversified portfolio strategy")

        return queries[:4]  # cap at 4
