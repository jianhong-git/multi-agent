"""LangGraph state machine for the multi-agent financial advisory system."""
import asyncio
from typing import Any, Dict

from langgraph.graph import END, StateGraph

from src.agents.advisor import AdvisorAgent
from src.agents.analyst import AnalystAgent
from src.agents.client import ClientAgent
from src.guardrails import ContentFilter
from src.models.messages import (
    AdvisorRecommendation,
    ConversationConclusion,
)
from src.models.state import State
from src.strategies.risk_based import RiskBasedAdvisorStrategy
from src.tools.internet_search import InternetSearchTool
from src.tools.knowledge_store import KnowledgeStoreTool
from src.utils import setup_logger

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------


async def client_query_node(state: State) -> Dict[str, Any]:
    """Generate (or receive) the next client query.
    
    - Iteration 1: generate initial query
    - Subsequent iterations: generate follow-up or prompt user in interactive mode
    - If user types 'done': mark resolved
    """
    profile = state["client_profile"]
    agent = ClientAgent(profile)
    iteration = state.get("current_iteration", 1)
    interactive = state.get("interactive_mode", False)
    no_follow_ups = state.get("no_follow_ups", False)

    logger.info("client_query_node | iteration=%d | interactive=%s", iteration, interactive)

    if iteration == 1:
        query = agent.generate_initial_query()
    elif interactive:
        print("\n" + "─" * 60)
        user_input = input("Your follow-up question (or 'done' to finish): ").strip()
        if user_input.lower() in ("done", "exit", "quit", ""):
            return {
                "is_resolved": True,
                "current_iteration": iteration,
                "conversation_history": state.get("conversation_history", [])
                + [{"role": "client", "content": "Session ended by user", "iteration": iteration}],
            }
        from src.models.messages import ClientQuery
        query = ClientQuery(
            text=user_input,
            profile_name=profile.name,
            is_follow_up=True,
        )
    elif no_follow_ups:
        return {
            "is_resolved": True,
            "current_iteration": iteration,
        }
    else:
        prev_rec = state.get("current_recommendation")
        prev_text = prev_rec.text if prev_rec else ""
        query = agent.generate_follow_up_query(prev_text)

    history = list(state.get("conversation_history", []))
    history.append({"role": "client", "content": query.text, "iteration": iteration})

    return {
        "current_query": query,
        "conversation_history": history,
        "current_iteration": iteration,
    }


async def advisor_task_node(state: State) -> Dict[str, Any]:
    """Translate the current client query into an AnalystTask."""
    profile = state["client_profile"]
    query = state["current_query"]
    strategy = RiskBasedAdvisorStrategy()
    guardrails = ContentFilter()
    advisor = AdvisorAgent(strategy=strategy, guardrails=guardrails)

    task = advisor.create_analyst_task(query, profile)
    logger.info("advisor_task_node | queries=%d", len(task.search_queries))

    return {"current_task": task}


async def analyst_research_node(state: State) -> Dict[str, Any]:
    """Execute research using the AnalystAgent."""
    task = state["current_task"]
    internet_tool = InternetSearchTool(max_results=5, timeout=2.0)
    knowledge_tool = KnowledgeStoreTool()
    analyst = AnalystAgent(internet_tool=internet_tool, knowledge_tool=knowledge_tool)

    research = await analyst.research(task)
    logger.info(
        "analyst_research_node | internet=%d | kb=%d",
        len(research.internet_results),
        len(research.knowledge_base_results),
    )

    return {"research_data": research}


async def advisor_respond_node(state: State) -> Dict[str, Any]:
    """Formulate and (on first iteration) display the recommendation."""
    profile = state["client_profile"]
    research = state["research_data"]
    iteration = state.get("current_iteration", 1)

    strategy = RiskBasedAdvisorStrategy()
    guardrails = ContentFilter()
    advisor = AdvisorAgent(strategy=strategy, guardrails=guardrails)

    recommendation = advisor.formulate_recommendation(research, profile)

    # Print recommendation in real-time
    print("\n" + "═" * 60)
    print(f"📊 ADVISOR RECOMMENDATION (Iteration {iteration})")
    print("═" * 60)
    print(recommendation.text)
    if recommendation.guardrail_violations:
        print(f"\n⚠️  Content filtered: {recommendation.guardrail_violations}")
    print("═" * 60)

    history = list(state.get("conversation_history", []))
    history.append({
        "role": "advisor",
        "content": recommendation.text[:500],
        "iteration": iteration,
        "guardrail_violations": recommendation.guardrail_violations,
    })

    logger.info(
        "advisor_respond_node | iteration=%d | violations=%d",
        iteration,
        len(recommendation.guardrail_violations),
    )

    return {
        "current_recommendation": recommendation,
        "conversation_history": history,
    }


async def hitl_review_node(state: State) -> Dict[str, Any]:
    """Optional human-in-the-loop review step."""
    if not state.get("hitl_enabled", False):
        return {}

    rec = state.get("current_recommendation")
    if not rec:
        return {}

    print("\n" + "─" * 60)
    print("🔍 HUMAN REVIEW — Advisor Recommendation")
    print("─" * 60)
    print(rec.text[:1000])
    print("─" * 60)
    decision = input("Approve this recommendation? [Y/n]: ").strip().lower()

    if decision in ("n", "no"):
        print("Recommendation rejected — advisor will revise.")
        return {"current_recommendation": None}

    print("Recommendation approved.")
    return {}


async def evaluate_node(state: State) -> Dict[str, Any]:
    """Evaluate whether the client is satisfied.
    
    In interactive mode, the client always gets to ask another question unless
    they explicitly said 'done'. In non-interactive mode, check goal coverage.
    """
    profile = state["client_profile"]
    rec = state.get("current_recommendation")
    interactive = state.get("interactive_mode", False)
    iteration = state.get("current_iteration", 1)
    max_iter = state.get("max_iterations", 5)

    # Increment iteration counter
    next_iteration = iteration + 1

    # Hard stop at max iterations
    if next_iteration > max_iter:
        logger.info("evaluate_node | reached max iterations (%d)", max_iter)
        return {"is_resolved": True, "current_iteration": next_iteration}

    # Interactive mode: never auto-satisfy — let the user decide
    if interactive:
        return {"is_resolved": False, "current_iteration": next_iteration}

    # Non-interactive: check goal satisfaction
    if rec:
        agent = ClientAgent(profile)
        satisfied = agent.evaluate_recommendation(rec)
        logger.info("evaluate_node | satisfied=%s | iteration=%d", satisfied, iteration)
        return {"is_resolved": satisfied, "current_iteration": next_iteration}

    return {"is_resolved": False, "current_iteration": next_iteration}


async def conclusion_node(state: State) -> Dict[str, Any]:
    """Generate the final ConversationConclusion."""
    profile = state["client_profile"]
    history = state.get("conversation_history", [])
    iterations = state.get("current_iteration", 1)
    rec = state.get("current_recommendation")

    # Build iteration details
    iteration_details = []
    advisor_messages = [m for m in history if m.get("role") == "advisor"]
    client_messages = [m for m in history if m.get("role") == "client"]

    for i, msg in enumerate(advisor_messages, start=1):
        iteration_details.append({
            "iteration": i,
            "query_preview": client_messages[i - 1]["content"][:100] if i <= len(client_messages) else "",
            "response_preview": msg["content"][:100],
            "guardrail_violations": msg.get("guardrail_violations", []),
        })

    final_recs = []
    if rec:
        for line in rec.text.split("\n"):
            if line.startswith("- ") or line.startswith("**"):
                final_recs.append(line.lstrip("- ").strip())
    final_recs = final_recs[:5] or ["Personalised financial plan provided above."]

    next_steps = [
        "Schedule a follow-up session in 3 months to review progress",
        "Open or review tax-advantaged accounts (401k, IRA)",
        "Set up automatic contributions to reach savings goals",
        f"Consult a licensed financial advisor for {"retirement" if "retirement" in str(profile.goals) else "personalised"} planning",
        "Review and update your financial plan annually",
    ]

    conclusion = ConversationConclusion(
        client_summary=profile.profile_summary,
        conversation_overview={
            "total_iterations": iterations - 1,
            "goals_count": len(profile.goals),
            "risk_profile": profile.risk_tolerance,
            "total_messages": len(history),
            "sources_consulted": state.get("research_data") and state["research_data"].sources_count or 0,
        },
        iteration_details=iteration_details,
        agent_collaboration=(
            f"Client Agent generated queries for {profile.name or 'client'}. "
            f"Advisor Agent coordinated research via Analyst Agent using concurrent "
            f"internet and knowledge-base searches. Guardrails applied to all recommendations."
        ),
        final_recommendations=final_recs,
        next_steps=next_steps,
        resolution_metrics={
            "goals_addressed": len(profile.goals),
            "iterations_used": iterations - 1,
            "max_iterations": state.get("max_iterations", 5),
            "resolved": state.get("is_resolved", False),
        },
    )

    print("\n" + "★" * 60)
    print("📋 CONVERSATION CONCLUSION")
    print("★" * 60)
    print(f"Client: {conclusion.client_summary}")
    print(f"Iterations: {conclusion.conversation_overview['total_iterations']}")
    print(f"Next steps: {'; '.join(conclusion.next_steps[:3])}")
    print("★" * 60)

    return {"conclusion": conclusion}


# ---------------------------------------------------------------------------
# Graph routing
# ---------------------------------------------------------------------------


def _route_from_client_query(state: State) -> str:
    """After generating a query, skip to conclusion if already resolved."""
    if state.get("is_resolved", False):
        return "conclusion"
    return "advisor_task"


def _route_from_evaluate(state: State) -> str:
    """After evaluating, loop back or conclude."""
    if state.get("is_resolved", False):
        return "conclusion"
    return "client_query"


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_graph(hitl_enabled: bool = False):
    """Construct and compile the LangGraph state machine.
    
    Args:
        hitl_enabled: Whether to include human-in-the-loop review.
    
    Returns:
        Compiled LangGraph graph ready for .ainvoke().
    """
    graph = StateGraph(State)

    # Register nodes
    graph.add_node("client_query", client_query_node)
    graph.add_node("advisor_task", advisor_task_node)
    graph.add_node("analyst_research", analyst_research_node)
    graph.add_node("advisor_respond", advisor_respond_node)
    graph.add_node("hitl_review", hitl_review_node)
    graph.add_node("evaluate", evaluate_node)
    graph.add_node("conclusion", conclusion_node)

    # Entry point
    graph.set_entry_point("client_query")

    # Edges
    graph.add_conditional_edges(
        "client_query",
        _route_from_client_query,
        {"conclusion": "conclusion", "advisor_task": "advisor_task"},
    )
    graph.add_edge("advisor_task", "analyst_research")
    graph.add_edge("analyst_research", "advisor_respond")
    graph.add_edge("advisor_respond", "hitl_review")
    graph.add_edge("hitl_review", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        _route_from_evaluate,
        {"conclusion": "conclusion", "client_query": "client_query"},
    )
    graph.add_edge("conclusion", END)

    return graph.compile()
