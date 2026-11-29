"""Secure REST API (FastAPI).

Security controls:
- API key auth (X-API-Key header, constant-time comparison); keys come from env, never from code
- per-key rate limiting (sliding window)
- strict input validation (Pydantic: lengths, patterns, enums)
- security headers, restricted CORS, generic error messages (no stack traces / secrets leaked)
"""
from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Path, Request, Security
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

from app import service
from app.config import get_settings
from app.db import InvalidTransition, get_store
from app.graph import mermaid
from app.models import ShipmentStatus
from app.telemetry import metrics, setup_logging
from app.tools.alerts import get_alerts
from app.tools.network import known_places

SHIPMENT_ID_PATTERN = r"^SHP-[A-Z0-9]{8}$"


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    yield


app = FastAPI(title="Smart Logistics & Accessibility Coordination Agent", version="1.0.0",
              description="SIH26002 – multi-agent logistics planner for the North Eastern Region", lifespan=lifespan)

app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in get_settings().cors_origins.split(",") if o.strip()],
                   allow_methods=["GET", "POST", "PATCH"], allow_headers=["X-API-Key", "Content-Type"])


@app.middleware("http")
async def security_headers(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Cache-Control"] = "no-store"
    parts = [p for p in request.url.path.split("/") if p][:2]
    metrics.observe("http." + (".".join(parts) or "root"), (time.perf_counter() - t0) * 1000)
    return response


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    metrics.incr("http.500")
    return JSONResponse(status_code=500, content={"detail": "internal error"})


# ---------------------------------------------------------------- auth + rate limit
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_hits: dict[str, deque] = defaultdict(deque)


def require_api_key(key: Optional[str] = Security(api_key_header)) -> str:
    if not key or not any(hmac.compare_digest(key, k) for k in get_settings().api_key_set):
        metrics.incr("http.401")
        raise HTTPException(status_code=401, detail="invalid or missing API key")
    window, limit = 60.0, get_settings().rate_limit_per_minute
    now = time.monotonic()
    q = _hits[key]
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= limit:
        metrics.incr("http.429")
        raise HTTPException(status_code=429, detail="rate limit exceeded", headers={"Retry-After": "60"})
    q.append(now)
    return key


# ---------------------------------------------------------------- schemas
class PlanIn(BaseModel):
    query: str = Field(min_length=3, max_length=500, examples=["Send 5 tonnes of rice from Guwahati to Tawang"])
    thread_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9\-]{4,40}$")


class StatusIn(BaseModel):
    status: Literal["DISPATCHED", "IN_TRANSIT", "DELAYED", "DELIVERED", "FAILED"]
    note: str = Field(default="", max_length=200)


class AlertIn(BaseModel):
    type: Literal["landslide", "flood", "closure", "snow", "restriction"] = "landslide"
    severity: Literal["low", "medium", "high"] = "high"
    location: str = Field(min_length=2, max_length=120)
    lat: float = Field(ge=21.0, le=30.0)
    lon: float = Field(ge=87.0, le=98.0)
    radius_km: float = Field(default=5.0, gt=0, le=50)
    edges: list[list[str]] = Field(default_factory=list, max_length=10)
    description: str = Field(default="", max_length=300)
    blocks_road: bool = True


class AlertPatch(BaseModel):
    active: bool


# ---------------------------------------------------------------- routes
@app.get("/health")
async def health():
    s = get_settings()
    return {"status": "ok", "llm": "gemini" if s.use_gemini else "mock", "routing": s.provider_list,
            "rag_backend": s.rag_backend}


@app.post("/v1/plan", dependencies=[Depends(require_api_key)])
async def plan(body: PlanIn):
    return await service.run_query(body.query, thread_id=body.thread_id)


@app.post("/v1/resume/{thread_id}", dependencies=[Depends(require_api_key)])
async def resume(thread_id: str = Path(pattern=r"^[A-Za-z0-9\-]{4,40}$")):
    return await service.resume(thread_id)


@app.get("/v1/shipments", dependencies=[Depends(require_api_key)])
async def list_shipments(limit: int = 50):
    return get_store().list(limit=max(1, min(limit, 200)))


@app.get("/v1/shipments/{sid}", dependencies=[Depends(require_api_key)])
async def get_shipment(sid: str = Path(pattern=SHIPMENT_ID_PATTERN)):
    shp = get_store().get(sid)
    if not shp:
        raise HTTPException(404, "shipment not found")
    return shp


@app.post("/v1/shipments/{sid}/status", dependencies=[Depends(require_api_key)])
async def update_status(body: StatusIn, sid: str = Path(pattern=SHIPMENT_ID_PATTERN)):
    try:
        return get_store().transition(sid, ShipmentStatus(body.status), actor="dispatcher", note=body.note)
    except KeyError:
        raise HTTPException(404, "shipment not found")
    except InvalidTransition as e:
        raise HTTPException(409, str(e))


@app.get("/v1/alerts", dependencies=[Depends(require_api_key)])
async def list_alerts():
    return [a.model_dump() for a in get_alerts().all()]


@app.post("/v1/alerts", dependencies=[Depends(require_api_key)], status_code=201)
async def add_alert(body: AlertIn):
    return get_alerts().add(**body.model_dump()).model_dump()


@app.patch("/v1/alerts/{alert_id}", dependencies=[Depends(require_api_key)])
async def patch_alert(body: AlertPatch, alert_id: str = Path(pattern=r"^ALT-[A-Z0-9]{3,8}$")):
    try:
        return get_alerts().set_active(alert_id, body.active).model_dump()
    except KeyError:
        raise HTTPException(404, "alert not found")


@app.get("/v1/places", dependencies=[Depends(require_api_key)])
async def places():
    return known_places()


@app.get("/v1/metrics", dependencies=[Depends(require_api_key)])
async def get_metrics():
    return metrics.snapshot()


@app.get("/v1/graph", dependencies=[Depends(require_api_key)])
async def graph_diagram():
    return {"mermaid": mermaid()}
