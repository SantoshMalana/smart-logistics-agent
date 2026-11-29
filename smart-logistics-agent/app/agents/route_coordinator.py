"""Route Coordinator agent.

- fetch:  get candidate routes from the routing tool (ORS -> OSRM -> offline graph)
- rank:   chain the Analyst's constraints into a per-route accessibility assessment, rank routes,
          and if every route is blocked, ask for a RE-PLAN that avoids the closed road segments.
"""
from __future__ import annotations

from datetime import datetime

from app.agents.accessibility import assess_route, blocked_edges
from app.agents.common import AgentState, agent_node, handoff
from app.telemetry import record_event
from app.tools.alerts import get_alerts
from app.tools.routing import get_routes

NAME = "route_coordinator"
MAX_REPLANS = 2


def _fetch_fallback(state, e):
    return {"routes": [], "route_provider": "none"}


@agent_node(NAME, "fetch", fallback=_fetch_fallback)
async def fetch(state: AgentState) -> dict:
    routes, provider, errors = await get_routes(state["origin_loc"], state["dest_loc"])
    warn = [f"routing degraded: {p} failed ({err[:80]})" for p, err in errors.items()] if errors else []
    msg = f"Fetched {len(routes)} candidate route(s) via {provider}."
    return {"routes": routes, "route_provider": provider, "warnings": warn,
            "agent_log": [handoff(NAME, "accessibility_analyst", msg + " Waiting for constraints to assess them.")]}


@agent_node(NAME, "replan", fallback=_fetch_fallback)
async def replan(state: AgentState) -> dict:
    avoid = {frozenset(e) for e in state.get("avoid_edges", [])}
    routes, provider, _ = await get_routes(state["origin_loc"], state["dest_loc"], avoid_edges=avoid)
    record_event("replan", NAME, avoid=[sorted(e) for e in avoid], n_routes=len(routes))
    return {"routes": routes, "route_provider": provider, "replans": state.get("replans", 0) + 1,
            "agent_log": [handoff(NAME, NAME, f"Re-planned avoiding {len(avoid)} closed segment(s): {len(routes)} new route(s).")]}


@agent_node(NAME, "rank")
async def rank(state: AgentState) -> dict:
    req = state["request"]
    constraints = state.get("constraints")
    month = req.travel_month or datetime.now().month
    origin_state = state["origin_loc"].state
    assessments = [assess_route(r, req, constraints, origin_state, month) for r in state.get("routes", [])]
    # keep the blocked routes from before a re-plan so the planner can explain what was avoided
    seen = {tuple(a.route.waypoints) for a in assessments}
    assessments += [a for a in state.get("blocked_assessments", []) if tuple(a.route.waypoints) not in seen]
    assessments.sort(key=lambda a: (not a.accessible, a.score))

    out = {"assessments": assessments, "needs_replan": False,
           "blocked_assessments": [a for a in assessments if not a.accessible]}
    accessible = [a for a in assessments if a.accessible]
    if not accessible and assessments and state.get("replans", 0) < MAX_REPLANS:
        avoid = {tuple(sorted(e)) for e in state.get("avoid_edges", [])}
        for a in assessments:
            for alert in get_alerts().for_route(a.route):
                if alert.blocks_road:
                    avoid.update(tuple(sorted(e)) for e in blocked_edges(alert, a.route))
        if len(avoid) > len(state.get("avoid_edges", [])):
            out["avoid_edges"] = [list(e) for e in sorted(avoid)]
            out["needs_replan"] = True
            out["agent_log"] = [handoff(NAME, "logistics_planner",
                                        f"All {len(assessments)} routes blocked; re-planning around {len(avoid)} closed segment(s).")]
            return out

    if accessible:
        best = accessible[0]
        msg = (f"Ranked {len(assessments)} route(s); best: {best.route.summary} "
               f"({best.route.duration_hr} h, risk {best.risk_score}, {best.vehicle}).")
    else:
        msg = f"No accessible route among {len(assessments)} candidate(s)."
    out["agent_log"] = [handoff(NAME, "logistics_planner", msg)]
    return out


def route_after_rank(state: AgentState) -> str:
    """Conditional edge: loop back to re-plan when every route is blocked (bounded by MAX_REPLANS)."""
    return "route_coordinator_replan" if state.get("needs_replan") else "planner_finalize"
