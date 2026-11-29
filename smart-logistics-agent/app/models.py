"""Typed data contracts shared by agents, tools, API and UI."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Intent(str, Enum):
    PLAN = "plan"          # plan a new shipment
    REROUTE = "reroute"    # re-plan an existing shipment (e.g. after a landslide)
    STATUS = "status"      # look up a shipment
    QUESTION = "question"  # answer from the knowledge base (RAG) only
    OUT_OF_SCOPE = "out_of_scope"  # politely refused, nothing generated
    UNKNOWN = "unknown"


class ShipmentStatus(str, Enum):
    CREATED = "CREATED"
    PLANNED = "PLANNED"
    DISPATCHED = "DISPATCHED"
    IN_TRANSIT = "IN_TRANSIT"
    DELAYED = "DELAYED"
    REROUTED = "REROUTED"
    DELIVERED = "DELIVERED"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"    # no accessible route found


VehicleType = Literal["light_truck", "medium_truck", "heavy_truck", "pickup", "4x4"]


class ShipmentRequest(BaseModel):
    """Structured version of the user's natural-language request (filled by the Planner)."""
    intent: Intent = Intent.PLAN
    origin: Optional[str] = None
    destination: Optional[str] = None
    cargo: str = "general goods"
    weight_tonnes: float = Field(default=2.0, ge=0.0, le=60.0)
    priority: Literal["normal", "urgent", "critical"] = "normal"
    perishable: bool = False
    shipment_id: Optional[str] = None
    travel_month: Optional[int] = Field(default=None, ge=1, le=12)
    assumptions: list[str] = Field(default_factory=list)   # defaults the planner had to assume (shown to the user)

    @field_validator("origin", "destination")
    @classmethod
    def _strip(cls, v: Optional[str]) -> Optional[str]:
        return v.strip() if isinstance(v, str) else v


class Location(BaseModel):
    name: str
    lat: float
    lon: float
    state: str = ""


class Route(BaseModel):
    route_id: str
    provider: str                      # ors | osrm | offline
    summary: str                       # e.g. "via Bhalukpong, Bomdila, Sela Pass"
    distance_km: float
    duration_hr: float
    coordinates: list[tuple[float, float]] = Field(default_factory=list)  # (lat, lon)
    waypoints: list[str] = Field(default_factory=list)                   # named places (offline graph)
    segments: list[dict] = Field(default_factory=list)                    # edge metadata (offline graph)


class RoadAlert(BaseModel):
    alert_id: str
    type: str                # landslide | flood | closure | snow | restriction
    severity: Literal["low", "medium", "high"]
    location: str
    lat: float
    lon: float
    radius_km: float = 10.0
    edges: list[list[str]] = Field(default_factory=list)  # offline-graph segments, e.g. [["Bhalukpong","Bomdila"]]
    description: str
    blocks_road: bool = False
    active: bool = True
    simulated: bool = True   # demo data, not a live feed


class WeatherRisk(BaseModel):
    location: str
    precipitation_mm: float = 0.0
    snowfall_cm: float = 0.0
    risk: Literal["low", "medium", "high"] = "low"
    source: str = "open-meteo"


class Constraints(BaseModel):
    """Output of the Accessibility Analyst."""
    permits_required: list[str] = Field(default_factory=list)
    max_recommended_gvw_tonnes: Optional[float] = None
    active_alerts: list[RoadAlert] = Field(default_factory=list)
    weather: list[WeatherRisk] = Field(default_factory=list)
    seasonal_notes: list[str] = Field(default_factory=list)
    knowledge_snippets: list[dict] = Field(default_factory=list)  # RAG evidence: {source, text}
    summary: str = ""


class RouteAssessment(BaseModel):
    route: Route
    accessible: bool
    blocked_by: list[str] = Field(default_factory=list)
    risk_score: float = 0.0        # 0 (safe) .. 1 (very risky)
    score: float = 0.0             # lower is better
    vehicle_ok: bool = True
    vehicle: Optional[str] = None        # e.g. "light_truck x2 trips"
    max_gvw_tonnes: Optional[float] = None
    delay_hr: float = 0.0                # expected delay from non-blocking alerts
    permits: list[str] = Field(default_factory=list)
    alerts: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class DeliveryPlan(BaseModel):
    shipment_id: str
    status: ShipmentStatus
    request: ShipmentRequest
    recommended: Optional[RouteAssessment] = None
    alternatives: list[RouteAssessment] = Field(default_factory=list)
    constraints: Optional[Constraints] = None
    recommended_vehicle: Optional[str] = None
    eta_hours: Optional[float] = None
    narrative: str = ""
    narrative_source: str = "template"      # template | gemini (fact-checked) | template (LLM text rejected)
    guardrails: list[str] = Field(default_factory=list)   # checks that ran on this plan
    warnings: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class KBAnswer(BaseModel):
    """Answer to a knowledge question — only from retrieved knowledge-base passages."""
    question: str
    answer: str
    answered: bool                       # False = "not in knowledge base", refused instead of guessing
    sources: list[dict] = Field(default_factory=list)   # {source, heading}
    mode: str = "extractive"             # extractive | gemini (fact-checked) | refused
    guardrails: list[str] = Field(default_factory=list)
