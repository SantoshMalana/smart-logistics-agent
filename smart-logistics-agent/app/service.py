"""Single entry point used by the API, the UI, the CLI, tests and evals."""
from __future__ import annotations

import uuid
from typing import Optional

from app.graph import get_graph
from app.telemetry import aspan, current_trace, metrics, record_event, setup_logging, start_request_trace

RECURSION_LIMIT = 25


def _serialize(state: dict, request_id: str, thread_id: str) -> dict:
    plan = state.get("plan")
    req = state.get("request")
    return {
        "request_id": request_id,
        "thread_id": thread_id,
        "intent": req.intent.value if req else None,
        "request": req.model_dump(mode="json") if req else None,
        "error": state.get("error"),
        "refusal": state.get("refusal"),
        "answer": state["answer"].model_dump(mode="json") if state.get("answer") else None,
        "plan": plan.model_dump(mode="json") if plan else None,
        "status_result": state.get("status_result"),
        "agent_log": state.get("agent_log", []),
        "warnings": state.get("warnings", []),
        "route_provider": state.get("route_provider"),
        "replans": state.get("replans", 0),
        "trace": current_trace(),
    }


async def run_query(text: str, thread_id: Optional[str] = None, request_id: Optional[str] = None) -> dict:
    setup_logging()
    rid = start_request_trace(request_id)
    tid = thread_id or f"t-{uuid.uuid4().hex[:10]}"
    config = {"configurable": {"thread_id": tid}, "recursion_limit": RECURSION_LIMIT}
    metrics.incr("requests.total")
    async with aspan("api", "run_query", thread_id=tid) as sp:
        try:
            state = await get_graph().ainvoke({"user_query": text}, config)
        except Exception as e:
            metrics.incr("requests.failed")
            record_event("workflow_failed", "graph", thread_id=tid, error=f"{type(e).__name__}: {str(e)[:200]}")
            sp.set(failed=True)
            return {"request_id": rid, "thread_id": tid, "error": f"workflow failed: {type(e).__name__}. "
                    f"It can be resumed from the last checkpoint with thread_id={tid}.",
                    "plan": None, "agent_log": [], "warnings": [], "trace": current_trace(), "resumable": True}
    return _serialize(state, rid, tid)


async def resume(thread_id: str) -> dict:
    """Resume a workflow that crashed mid-way from its last LangGraph checkpoint."""
    setup_logging()
    rid = start_request_trace()
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    snapshot = await get_graph().aget_state(config)
    if not snapshot or not snapshot.values:
        return {"request_id": rid, "thread_id": thread_id, "error": "no checkpoint for this thread_id", "plan": None}
    if not snapshot.next:
        return _serialize(snapshot.values, rid, thread_id)
    record_event("resume", "graph", thread_id=thread_id, next=list(snapshot.next))
    state = await get_graph().ainvoke(None, config)
    return _serialize(state, rid, thread_id)
