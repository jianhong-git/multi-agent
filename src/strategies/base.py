"""Abstract base strategy for the AdvisorAgent."""
from abc import ABC, abstractmethod
from typing import List

from src.models.profiles import ClientProfile


class AdvisorStrategy(ABC):
    """Strategy interface for advisor decision-making.
    
    Concrete strategies implement different approaches to:
    - Deciding when to request analyst research
    - Prioritising client goals
    - Generating targeted search queries
    """

    @abstractmethod
    def should_request_research(self, query: str, profile: ClientProfile) -> bool:
        """Determine whether research should be requested for this query.
        
        Args:
            query: The client's query text.
            profile: The client's profile.
        
        Returns:
            True if analyst research should be triggered.
        """

    @abstractmethod
    def prioritize_goals(self, goals: List[str], profile: ClientProfile) -> List[str]:
        """Return the goals list ordered by priority for this profile.
        
        Args:
            goals: Unordered list of client goals.
            profile: The client's profile.
        
        Returns:
            Goals sorted from highest to lowest priority.
        """

    @abstractmethod
    def extract_search_queries(self, query: str, profile: ClientProfile) -> List[str]:
        """Generate a list of targeted search queries based on the client request.
        
        Args:
            query: The client's query text.
            profile: The client's profile.
        
        Returns:
            List of 2-4 search query strings.
        """
