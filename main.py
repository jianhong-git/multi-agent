#!/usr/bin/env python3
"""Main entry point for the multi-agent financial advisory system."""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

from src.graph import build_graph
from src.models.profiles import ClientProfile
from src.models.state import State
from src.utils import setup_logger

logger = setup_logger(__name__)

# ---------------------------------------------------------------------------
# Pre-configured client profiles
# ---------------------------------------------------------------------------

PROFILES: Dict[str, ClientProfile] = {
    "conservative": ClientProfile(
        name="Conservative Carol",
        age=55,
        risk_tolerance="low",
        annual_income=85_000,
        current_assets={"401k": 300_000, "savings": 50_000, "bonds": 20_000},
        goals=["retirement", "capital_preservation"],
    ),
    "balanced": ClientProfile(
        name="Balanced Ben",
        age=35,
        risk_tolerance="medium",
        annual_income=120_000,
        current_assets={"401k": 80_000, "savings": 50_000},
        goals=["retirement", "house_down_payment"],
    ),
    "aggressive": ClientProfile(
        name="Aggressive Amy",
        age=28,
        risk_tolerance="high",
        annual_income=95_000,
        current_assets={"401k": 30_000, "savings": 15_000},
        goals=["wealth_building", "early_retirement"],
    ),
}


# ---------------------------------------------------------------------------
# Core execution logic
# ---------------------------------------------------------------------------


async def run_for_profile(
    profile: ClientProfile,
    graph,
    interactive: bool = False,
    no_follow_ups: bool = False,
    hitl_enabled: bool = False,
) -> State:
    """Execute the advisory graph for a single client profile.

    Args:
        profile: The client's financial profile.
        graph: Compiled LangGraph graph.
        interactive: Whether to prompt the user for follow-up questions.
        no_follow_ups: If True, skip all follow-up iterations.
        hitl_enabled: Whether to enable human-in-the-loop review.

    Returns:
        Final state after graph execution completes.
    """
    print("\n" + "▓" * 60)
    print(f"  Starting advisory session for: {profile.name}")
    print(f"  Risk: {profile.risk_tolerance} | Age: {profile.age} | "
          f"Income: ${profile.annual_income:,.0f}")
    print("▓" * 60)

    initial_state: State = {
        "conversation_history": [],
        "client_profile": profile,
        "current_query": None,
        "current_task": None,
        "research_data": None,
        "current_recommendation": None,
        "conclusion": None,
        "is_resolved": False,
        "current_iteration": 1,
        "max_iterations": 5,
        "interactive_mode": interactive,
        "hitl_enabled": hitl_enabled,
        "no_follow_ups": no_follow_ups,
        "error_message": None,
    }

    final_state = await graph.ainvoke(initial_state)

    conclusion = final_state.get("conclusion")
    if conclusion:
        logger.info(
            "Session complete for '%s': %d iteration(s)",
            profile.name,
            conclusion.conversation_overview.get("total_iterations", 0),
        )
    else:
        rec = final_state.get("current_recommendation")
        if rec:
            logger.info("Session complete for '%s' (no conclusion node reached)", profile.name)

    return final_state


def _save_results(results: Dict[str, State], filepath: str) -> None:
    """Serialise results to a JSON file."""
    output = {}
    for name, state in results.items():
        conclusion = state.get("conclusion")
        rec = state.get("current_recommendation")
        output[name] = {
            "profile": name,
            "conclusion": conclusion.model_dump(mode="json") if conclusion else None,
            "final_recommendation": rec.text[:500] if rec else None,
            "iterations": state.get("current_iteration", 0),
        }
    Path(filepath).write_text(json.dumps(output, indent=2, default=str))
    print(f"\n💾 Results saved to: {filepath}")


def _print_comparison(results: Dict[str, State]) -> None:
    """Print a side-by-side comparison summary for all profiles."""
    print("\n" + "═" * 70)
    print("📊 MULTI-PROFILE COMPARISON SUMMARY")
    print("═" * 70)
    for name, state in results.items():
        profile = state["client_profile"]
        rec = state.get("current_recommendation")
        conclusion = state.get("conclusion")
        iterations = conclusion.conversation_overview.get("total_iterations", 0) if conclusion else 0
        risk = profile.risk_tolerance

        # Extract allocation from recommendation
        alloc = "N/A"
        if rec:
            for line in rec.text.split("\n"):
                if "%" in line and ("bonds" in line.lower() or "stocks" in line.lower()):
                    alloc = line.strip().lstrip("*").rstrip("*").strip()
                    break

        print(f"\n  {profile.name} ({risk.upper()} risk, age {profile.age}):")
        print(f"    Allocation:  {alloc}")
        print(f"    Iterations:  {iterations}")
        print(f"    Goals:       {', '.join(profile.goals)}")
    print("═" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Agent Financial Advisory System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py balanced
  python main.py conservative --no-follow-ups
  python main.py aggressive --interactive
  python main.py all --save results.json
        """,
    )
    parser.add_argument(
        "profile",
        choices=["conservative", "balanced", "aggressive", "all"],
        help="Client profile to run (or 'all' to run all three)",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Enable interactive follow-up questions",
    )
    parser.add_argument(
        "--no-follow-ups",
        action="store_true",
        dest="no_follow_ups",
        help="Skip follow-up iterations (run once and exit)",
    )
    parser.add_argument(
        "--hitl",
        action="store_true",
        help="Enable human-in-the-loop review of recommendations",
    )
    parser.add_argument(
        "--save",
        metavar="FILE",
        help="Save results to a JSON file",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()
    logger.info(
        "Starting multi-agent advisory system | profile=%s | interactive=%s",
        args.profile,
        args.interactive,
    )

    graph = build_graph(hitl_enabled=args.hitl)

    results: Dict[str, State] = {}

    if args.profile == "all":
        for key, profile in PROFILES.items():
            state = await run_for_profile(
                profile,
                graph,
                interactive=False,  # 'all' mode is never interactive
                no_follow_ups=True,  # run each once for comparison
                hitl_enabled=args.hitl,
            )
            results[key] = state
        _print_comparison(results)
    else:
        profile = PROFILES[args.profile]
        state = await run_for_profile(
            profile,
            graph,
            interactive=args.interactive,
            no_follow_ups=args.no_follow_ups,
            hitl_enabled=args.hitl,
        )
        results[args.profile] = state

    if args.save:
        _save_results(results, args.save)

    logger.info("Advisory system run complete.")


if __name__ == "__main__":
    asyncio.run(main())
