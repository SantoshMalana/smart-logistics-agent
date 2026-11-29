"""Small geometry helpers (no external GIS dependency)."""
from __future__ import annotations

import math

R_EARTH_KM = 6371.0


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * R_EARTH_KM * math.asin(math.sqrt(h))


def _to_xy(p: tuple[float, float], lat0: float) -> tuple[float, float]:
    """Equirectangular projection in km — accurate enough over a few hundred km."""
    return (math.radians(p[1]) * R_EARTH_KM * math.cos(math.radians(lat0)), math.radians(p[0]) * R_EARTH_KM)


def point_segment_km(p: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    lat0 = p[0]
    px, py = _to_xy(p, lat0)
    ax, ay = _to_xy(a, lat0)
    bx, by = _to_xy(b, lat0)
    dx, dy = bx - ax, by - ay
    if dx == dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def polyline_distance_km(p: tuple[float, float], line: list[tuple[float, float]]) -> float:
    if not line:
        return float("inf")
    if len(line) == 1:
        return haversine_km(p, line[0])
    return min(point_segment_km(p, line[i], line[i + 1]) for i in range(len(line) - 1))


def downsample(line: list[tuple[float, float]], max_points: int = 300) -> list[tuple[float, float]]:
    if len(line) <= max_points:
        return line
    step = len(line) / max_points
    out = [line[int(i * step)] for i in range(max_points)]
    out.append(line[-1])
    return out
