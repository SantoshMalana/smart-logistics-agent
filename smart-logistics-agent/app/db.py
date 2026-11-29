"""Shipment state store (SQLite via SQLAlchemy) with an explicit state machine.

Every status change is validated against ALLOWED_TRANSITIONS and recorded as an event,
so we always have an audit trail of what each agent did to a shipment.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from sqlalchemy import DateTime, ForeignKey, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from app.config import get_settings
from app.models import ShipmentStatus as S

ALLOWED_TRANSITIONS: dict[S, set[S]] = {
    S.CREATED: {S.PLANNED, S.BLOCKED, S.FAILED},
    S.PLANNED: {S.DISPATCHED, S.REROUTED, S.BLOCKED, S.FAILED},
    S.BLOCKED: {S.PLANNED, S.REROUTED, S.FAILED},
    S.DISPATCHED: {S.IN_TRANSIT, S.DELAYED, S.REROUTED, S.FAILED},
    S.IN_TRANSIT: {S.DELAYED, S.REROUTED, S.DELIVERED, S.FAILED},
    S.DELAYED: {S.IN_TRANSIT, S.REROUTED, S.DELIVERED, S.FAILED},
    S.REROUTED: {S.PLANNED, S.DISPATCHED, S.IN_TRANSIT, S.BLOCKED, S.REROUTED, S.FAILED},
    S.DELIVERED: set(),
    S.FAILED: set(),
}


class InvalidTransition(ValueError):
    pass


class Base(DeclarativeBase):
    pass


class ShipmentRow(Base):
    __tablename__ = "shipments"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    origin: Mapped[str] = mapped_column(String(120))
    destination: Mapped[str] = mapped_column(String(120))
    cargo: Mapped[str] = mapped_column(String(200), default="general goods")
    weight_tonnes: Mapped[float] = mapped_column(default=0.0)
    priority: Mapped[str] = mapped_column(String(20), default="normal")
    status: Mapped[str] = mapped_column(String(20), default=S.CREATED.value)
    plan_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    events: Mapped[list["ShipmentEvent"]] = relationship(back_populates="shipment", order_by="ShipmentEvent.id")


class ShipmentEvent(Base):
    __tablename__ = "shipment_events"
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    shipment_id: Mapped[str] = mapped_column(ForeignKey("shipments.id"))
    from_status: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    to_status: Mapped[str] = mapped_column(String(20))
    actor: Mapped[str] = mapped_column(String(60))        # which agent made the change
    note: Mapped[str] = mapped_column(Text, default="")
    at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    shipment: Mapped[ShipmentRow] = relationship(back_populates="events")


class ShipmentStore:
    def __init__(self, database_url: Optional[str] = None):
        url = database_url or get_settings().database_url
        if url.startswith("sqlite:///") and ":memory:" not in url:
            Path(url.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {})
        Base.metadata.create_all(self.engine)
        self._session = sessionmaker(self.engine, expire_on_commit=False)

    # ---- CRUD -------------------------------------------------------------
    def create(self, origin: str, destination: str, cargo: str, weight_tonnes: float,
               priority: str, actor: str = "logistics_planner") -> str:
        sid = "SHP-" + uuid.uuid4().hex[:8].upper()
        with self._session() as s, s.begin():
            s.add(ShipmentRow(id=sid, origin=origin, destination=destination, cargo=cargo,
                              weight_tonnes=weight_tonnes, priority=priority, status=S.CREATED.value))
            s.add(ShipmentEvent(shipment_id=sid, from_status=None, to_status=S.CREATED.value,
                                actor=actor, note="shipment created"))
        return sid

    def get(self, sid: str) -> Optional[dict]:
        with self._session() as s:
            row = s.get(ShipmentRow, sid)
            if not row:
                return None
            return self._to_dict(row, s)

    def list(self, limit: int = 50) -> list[dict]:
        with self._session() as s:
            rows = s.scalars(select(ShipmentRow).order_by(ShipmentRow.created_at.desc()).limit(limit)).all()
            return [self._to_dict(r, s, include_events=False) for r in rows]

    def transition(self, sid: str, to: S, actor: str, note: str = "") -> dict:
        with self._session() as s, s.begin():
            row = s.get(ShipmentRow, sid)
            if not row:
                raise KeyError(f"shipment {sid} not found")
            current = S(row.status)
            if to not in ALLOWED_TRANSITIONS[current]:
                raise InvalidTransition(f"{current.value} -> {to.value} is not allowed")
            row.status = to.value
            row.updated_at = datetime.utcnow()
            s.add(ShipmentEvent(shipment_id=sid, from_status=current.value, to_status=to.value,
                                actor=actor, note=note))
        return self.get(sid)  # type: ignore[return-value]

    def save_plan(self, sid: str, plan_dict: dict) -> None:
        with self._session() as s, s.begin():
            row = s.get(ShipmentRow, sid)
            if not row:
                raise KeyError(sid)
            row.plan_json = json.dumps(plan_dict, default=str)
            row.updated_at = datetime.utcnow()

    # ---- helpers ------------------------------------------------------------
    @staticmethod
    def _to_dict(row: ShipmentRow, s: Session, include_events: bool = True) -> dict:
        d = {
            "id": row.id, "origin": row.origin, "destination": row.destination, "cargo": row.cargo,
            "weight_tonnes": row.weight_tonnes, "priority": row.priority, "status": row.status,
            "created_at": row.created_at.isoformat(), "updated_at": row.updated_at.isoformat(),
            "plan": json.loads(row.plan_json) if row.plan_json else None,
        }
        if include_events:
            d["events"] = [
                {"from": e.from_status, "to": e.to_status, "actor": e.actor, "note": e.note, "at": e.at.isoformat()}
                for e in row.events
            ]
        return d


_store: Optional[ShipmentStore] = None


def get_store() -> ShipmentStore:
    global _store
    if _store is None:
        _store = ShipmentStore()
    return _store


def set_store(store: ShipmentStore) -> None:
    """Used by tests to inject an in-memory store."""
    global _store
    _store = store
