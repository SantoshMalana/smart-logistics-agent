"""The multi-agent workflow as a LangGraph state machine.

                         ┌──────────────► status_lookup ───────────────┐
                         ├──────────────► knowledge_answer (RAG only) ─┤
                         ├──────────────► planner_finalize (refusal) ──┤
 START ─► planner_intake ┤                                             │
                         ├─► accessibility_analyst ─┐  (parallel)      │
                         └─► route_coordinator_fetch ┴─► route_coordinator_rank ─► planner_finalize ─► END
                                                            ▲      │ all routes blocked
                                                            └── route_coordinator_replan

- Task delegation:   the Planner decides which agents run (conditional edge).
- Async execution:   Analyst and Coordinator-fetch run in the same super-step, concurrently.
- Workflow chaining: Analyst constraints + fetched routes -> rank -> Planner synthesis.
- Recovery:          node-level fallbacks, bounded re-plan loop, checkpoints (resume by thread_id).
"""
from __future__ import annotations

from functools import lru_cache

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents import accessibility, planner, route_coordinator
from app.agents.common import AgentState


def build_graph(checkpointer=None):
    g = StateGraph(AgentState)
    g.add_node("planner_intake", planner.intake)
    g.add_node("accessibility_analyst", accessibility.analyze)
    g.add_node("route_coordinator_fetch", route_coordinator.fetch)
    g.add_node("route_coordinator_rank", route_coordinator.rank)
    g.add_node("route_coordinator_replan", route_coordinator.replan)
    g.add_node("planner_finalize", planner.finalize)
    g.add_node("status_lookup", planner.status_lookup)
    g.add_node("knowledge_answer", accessibility.answer_question)

    g.add_edge(START, "planner_intake")
    g.add_conditional_edges("planner_intake", planner.route_after_intake,
                            ["accessibility_analyst", "route_coordinator_fetch", "status_lookup", "knowledge_answer",
                             "planner_finalize"])
    g.add_edge("knowledge_answer", END)
    g.add_edge(["accessibility_analyst", "route_coordinator_fetch"], "route_coordinator_rank")  # join
    g.add_conditional_edges("route_coordinator_rank", route_coordinator.route_after_rank,
                            ["route_coordinator_replan", "planner_finalize"])
    g.add_edge("route_coordinator_replan", "route_coordinator_rank")
    g.add_edge("planner_finalize", END)
    g.add_edge("status_lookup", END)
    return g.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())


@lru_cache
def get_graph():
    return build_graph()


def mermaid() -> str:
    """Diagram of the compiled graph (handy for the project report)."""
    return get_graph().get_graph().draw_mermaid()
