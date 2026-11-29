"""Shared agent plumbing: graph state, node wrapper (telemetry + error containment), vehicle catalogue."""
from __future__ import annotations

import functools
import operator
from typing import Annotated, Any, Awaitable, Callable, Optional, TypedDict

from app.models import Constraints, DeliveryPlan, KBAnswer, Location, Route, RouteAssessment, ShipmentRequest
from app.telemetry import aspan, record_event


class AgentState(TypedDict, total=False):
    user_query: str
    request: ShipmentRequest
    origin_loc: Optional[Location]
    dest_loc: Optional[Location]
    shipment_id: Optional[str]
    previous_status: Optional[str]
    routes: list[Route]
    route_provider: str
    constraints: Constraints
    assessments: list[RouteAssessment]
    blocked_assessments: list[RouteAssessment]
    avoid_edges: list[list[str]]
    replans: int
    needs_replan: bool
    plan: Optional[DeliveryPlan]
    status_result: Optional[dict]
    answer: Optional[KBAnswer]
    refusal: Optional[str]
    error: Optional[str]
    # append-only channels (both parallel branches write to these)
    warnings: Annotated[list[str], operator.add]
    agent_log: Annotated[list[dict], operator.add]


def handoff(frm: str, to: str, message: str) -> dict:
    """A delegation / handoff message between agents (shown in the UI as the agent conversation)."""
    return {"from": frm, "to": to, "message": message}


def agent_node(agent: str, step: str, fallback: Optional[Callable[[AgentState, Exception], dict]] = None):
    """Wrap a LangGraph node: telemetry span + contain unexpected failures so one broken
    agent degrades the plan instead of crashing the whole workflow."""

    def deco(fn: Callable[[AgentState], Awaitable[dict]]):
        @functools.wraps(fn)
        async def wrapper(state: AgentState) -> dict:
            async with aspan("agent", f"{agent}.{step}") as sp:
                try:
                    out = await fn(state)
                    sp.set(keys=",".join(sorted(out.keys())))
                    return out
                except Exception as e:
                    sp.set(recovered=fallback is not None)
                    if fallback is None:
                        raise
                    record_event("agent_recovered", f"{agent}.{step}", error=f"{type(e).__name__}: {str(e)[:150]}")
                    out = fallback(state, e)
                    out.setdefault("warnings", []).append(f"{agent} {step} degraded: {type(e).__name__}")
                    return out
        return wrapper
    return deco


# ---------------------------------------------------------------- vehicles
# payload = cargo tonnes it can carry, gvw = loaded gross vehicle weight (planning assumptions)
VEHICLES: list[dict[str, Any]] = [
    {"type": "pickup", "payload_t": 1.5, "gvw_t": 3.5},
    {"type": "light_truck", "payload_t": 4.0, "gvw_t": 7.5},
    {"type": "medium_truck", "payload_t": 9.0, "gvw_t": 16.0},
    {"type": "heavy_truck", "payload_t": 25.0, "gvw_t": 40.0},
]


def choose_vehicle(cargo_t: float, route_limit_gvw_t: float) -> dict:
    """Pick the vehicle that moves the cargo in the fewest trips within the route's GVW limit."""
    allowed = [v for v in VEHICLES if v["gvw_t"] <= route_limit_gvw_t] or [VEHICLES[0]]
    # smallest vehicle that carries everything in one trip
    for v in allowed:
        if v["payload_t"] >= cargo_t:
            return {"type": v["type"], "trips": 1, "gvw_t": v["gvw_t"]}
    biggest = allowed[-1]
    trips = int(-(-cargo_t // biggest["payload_t"]))  # ceil
    return {"type": biggest["type"], "trips": trips, "gvw_t": biggest["gvw_t"]}
