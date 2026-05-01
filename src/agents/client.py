"""Client agent — generates queries and evaluates advisor recommendations."""
from typing import Dict, List

from src.models.messages import AdvisorRecommendation, ClientQuery
from src.models.profiles import ClientProfile
from src.utils import setup_logger

logger = setup_logger(__name__)


class ClientAgent:
    """Represents the financial advisory client.
    
    Responsibilities:
    - Generate initial and follow-up queries based on the client profile
    - Evaluate recommendations to determine if all goals have been addressed
    """

    # Mapping from goal identifier to relevant keywords
    _GOAL_KEYWORDS: Dict[str, List[str]] = {
        "retirement": ["retirement", "retire", "401k", "ira", "pension", "roth"],
        "early_retirement": ["early retirement", "retire early", "financial independence", "fire"],
        "capital_preservation": ["capital preservation", "preserve", "conservative", "bonds", "stability"],
        "wealth_building": ["wealth building", "growth", "accumulate", "invest", "equity"],
        "house_down_payment": ["house", "home", "mortgage", "down payment", "real estate", "property"],
        "debt_management": ["debt", "loan", "pay off", "credit", "interest"],
        "tax_optimization": ["tax", "taxes", "deduction", "roth", "tax-advantaged"],
        "education": ["education", "529", "college", "tuition"],
        "emergency_fund": ["emergency fund", "emergency", "liquid savings", "cash reserve"],
        "estate_planning": ["estate", "will", "trust", "inheritance", "beneficiary"],
    }

    def __init__(self, profile: ClientProfile) -> None:
        self.profile = profile
        logger.debug("ClientAgent initialised for '%s'", profile.name or "unnamed")

    # ------------------------------------------------------------------
    # Query generation
    # ------------------------------------------------------------------

    def generate_initial_query(self) -> ClientQuery:
        """Build the opening query from the client profile."""
        goals_str = ", ".join(self.profile.goals) if self.profile.goals else "general financial planning"
        text = (
            f"I am {self.profile.name or 'a client'}, age {self.profile.age}, "
            f"with a {self.profile.risk_tolerance} risk tolerance and an annual income of "
            f"${self.profile.annual_income:,.0f}. My total assets are approximately "
            f"${self.profile.total_assets:,.0f}. "
            f"My primary financial goals are: {goals_str}. "
            f"Please provide personalised financial advice aligned with my profile."
        )
        logger.info("ClientAgent generating initial query for '%s'", self.profile.name)
        return ClientQuery(
            text=text,
            profile_name=self.profile.name,
            is_follow_up=False,
        )

    def generate_follow_up_query(self, previous_advice: str) -> ClientQuery:
        """Build a follow-up query after receiving initial advice."""
        unmet = self._identify_unmet_goals(previous_advice)
        if unmet:
            focus = ", ".join(unmet)
            text = (
                f"Thank you for the initial advice. However, I would like more specific "
                f"guidance on these goals that weren't fully addressed: {focus}. "
                f"Could you provide more detailed recommendations, particularly around "
                f"specific investment vehicles and timelines suitable for my "
                f"{self.profile.risk_tolerance} risk profile and age {self.profile.age}?"
            )
        else:
            text = (
                f"Thank you for the advice. Could you elaborate on the implementation "
                f"steps and any potential risks I should be aware of given my "
                f"{self.profile.risk_tolerance} risk tolerance?"
            )
        logger.info("ClientAgent generating follow-up query for '%s'", self.profile.name)
        return ClientQuery(
            text=text,
            profile_name=self.profile.name,
            is_follow_up=True,
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_recommendation(self, recommendation: AdvisorRecommendation) -> bool:
        """Return True only if ALL client goals are mentioned in the recommendation.
        
        Each goal must have at least one of its keywords present in the text.
        """
        rec_lower = recommendation.text.lower()
        for goal in self.profile.goals:
            keywords = self._get_goal_keywords(goal)
            if not any(kw.lower() in rec_lower for kw in keywords):
                logger.debug("Goal '%s' not addressed in recommendation", goal)
                return False
        logger.debug("All goals addressed — client satisfied")
        return True

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_goal_keywords(self, goal: str) -> List[str]:
        """Return keywords associated with a given goal identifier."""
        goal_lower = goal.lower()
        # Direct lookup first
        if goal_lower in self._GOAL_KEYWORDS:
            return self._GOAL_KEYWORDS[goal_lower]
        # Fuzzy match
        for key, keywords in self._GOAL_KEYWORDS.items():
            if key in goal_lower or goal_lower in key:
                return keywords
        # Fall back to the goal text itself
        return [goal_lower]

    def _identify_unmet_goals(self, advice_text: str) -> List[str]:
        """Return goals not mentioned in the advice text."""
        advice_lower = advice_text.lower()
        unmet = []
        for goal in self.profile.goals:
            keywords = self._get_goal_keywords(goal)
            if not any(kw.lower() in advice_lower for kw in keywords):
                unmet.append(goal)
        return unmet
