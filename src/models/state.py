"""LangGraph state definition."""
from typing import Any, Dict, List, Optional
from typing_extensions import TypedDict

from src.models.profiles import ClientProfile
from src.models.messages import (
    ClientQuery,
    AnalystTask,
    AnalystResponse,
    AdvisorRecommendation,
    ConversationConclusion,
)


class State(TypedDict, total=False):
    """Shared state passed between all nodes in the LangGraph graph.
    
    Fields (14 total):
    - conversation_history: All messages exchanged so far
    - client_profile: The active ClientProfile
    - current_query: Latest ClientQuery
    - current_task: Latest AnalystTask
    - research_data: Latest AnalystResponse
    - current_recommendation: Latest AdvisorRecommendation
    - conclusion: Final ConversationConclusion
    - is_resolved: Whether client is satisfied
    - current_iteration: Iteration counter (1-based)
    - max_iterations: Maximum allowed iterations
    - interactive_mode: Whether running interactively
    - hitl_enabled: Whether human-in-the-loop review is active
    - no_follow_ups: Whether to skip follow-up queries
    - error_message: Any error that occurred
    """

    conversation_history: List[Dict[str, Any]]
    client_profile: ClientProfile
    current_query: Optional[ClientQuery]
    current_task: Optional[AnalystTask]
    research_data: Optional[AnalystResponse]
    current_recommendation: Optional[AdvisorRecommendation]
    conclusion: Optional[ConversationConclusion]
    is_resolved: bool
    current_iteration: int
    max_iterations: int
    interactive_mode: bool
    hitl_enabled: bool
    no_follow_ups: bool
    error_message: Optional[str]
