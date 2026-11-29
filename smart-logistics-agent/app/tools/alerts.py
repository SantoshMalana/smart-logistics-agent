"""Road-alert service (SIMULATED feed) and alert-to-route matching."""
from __future__ import annotations

import json
import threading
import uuid
from typing import Optional

from app.config import DATA_DIR
from app.models import RoadAlert, Route
from app.tools.geo import polyline_distance_km


class AlertService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        raw = json.loads((DATA_DIR / "road_alerts.json").read_text(encoding="utf-8"))
        with self._lock:
            self._alerts = {a["alert_id"]: RoadAlert(**a) for a in raw["alerts"]}

    def all(self) -> list[RoadAlert]:
        with self._lock:
            return list(self._alerts.values())

    def active(self) -> list[RoadAlert]:
        return [a for a in self.all() if a.active]

    def set_active(self, alert_id: str, active: bool) -> RoadAlert:
        with self._lock:
            a = self._alerts[alert_id]
            a.active = active
            return a

    def add(self, **fields) -> RoadAlert:
        fields.setdefault("alert_id", "ALT-" + uuid.uuid4().hex[:6].upper())
        fields.setdefault("simulated", True)
        a = RoadAlert(**fields)
        with self._lock:
            self._alerts[a.alert_id] = a
        return a

    @staticmethod
    def affects(alert: RoadAlert, route: Route) -> bool:
        """Offline routes: match by road segment. Live routes: match by distance to geometry."""
        if route.provider == "offline" or (alert.edges and route.segments):
            seg_keys = {frozenset((s["from"], s["to"])) for s in route.segments}
            if alert.edges:
                return any(frozenset(e) in seg_keys for e in alert.edges if len(e) == 2)
        return polyline_distance_km((alert.lat, alert.lon), route.coordinates) <= alert.radius_km

    def for_route(self, route: Route) -> list[RoadAlert]:
        return [a for a in self.active() if self.affects(a, route)]


_service: Optional[AlertService] = None


def get_alerts() -> AlertService:
    global _service
    if _service is None:
        _service = AlertService()
    return _service
