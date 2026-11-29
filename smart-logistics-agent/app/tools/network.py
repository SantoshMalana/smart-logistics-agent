"""Offline North-East road network: gazetteer (place lookup) + graph router.

This is the last-resort routing provider, so the system still works when ORS and OSRM are down
(or when there is no internet at all during a demo).
"""
from __future__ import annotations

import difflib
import json
from functools import lru_cache
from itertools import islice
from typing import Optional

import networkx as nx

from app.config import DATA_DIR
from app.models import Location, Route
from app.tools.geo import polyline_distance_km


@lru_cache
def _raw() -> dict:
    return json.loads((DATA_DIR / "road_network.json").read_text(encoding="utf-8"))


@lru_cache
def graph() -> nx.Graph:
    data = _raw()
    speeds = data["speeds_kmph"]
    g = nx.Graph()
    for name, n in data["nodes"].items():
        g.add_node(name, lat=n["lat"], lon=n["lon"], state=n.get("state", ""))
    for e in data["edges"]:
        hours = e["km"] / speeds[e["terrain"]]
        g.add_edge(e["a"], e["b"], **{**e, "hours": round(hours, 2)})
    return g


# ---------------------------------------------------------------- gazetteer
@lru_cache
def _alias_index() -> dict[str, str]:
    idx: dict[str, str] = {}
    for name, n in _raw()["nodes"].items():
        idx[name.lower()] = name
        for a in n.get("aliases", []):
            idx[a.lower()] = name
    return idx


def known_places() -> list[str]:
    return sorted(_raw()["nodes"].keys())


def resolve_place(text: Optional[str]) -> Optional[Location]:
    """Exact / alias / fuzzy match of a place name against the gazetteer."""
    if not text:
        return None
    idx = _alias_index()
    key = text.strip().lower()
    name = idx.get(key)
    if not name:
        match = difflib.get_close_matches(key, list(idx.keys()), n=1, cutoff=0.8)
        name = idx[match[0]] if match else None
    if not name:
        return None
    n = _raw()["nodes"][name]
    return Location(name=name, lat=n["lat"], lon=n["lon"], state=n.get("state", ""))


def find_places_in_text(text: str) -> list[str]:
    """Return gazetteer places mentioned in free text, in order of appearance (used by mock LLM)."""
    low = text.lower()
    hits: list[tuple[int, str]] = []
    for alias, name in _alias_index().items():
        pos = low.find(alias)
        if pos >= 0 and all(name != h[1] for h in hits):
            hits.append((pos, name))
    hits.sort()
    # drop places that are substrings of longer matched places at the same position (e.g. "sela" vs "sela pass")
    out: list[str] = []
    for pos, name in hits:
        if not any(pos == p and len(n) > len(name) for p, n in hits):
            out.append(name)
    return out


def nearest_node(lat: float, lon: float, max_km: float = 25.0) -> Optional[str]:
    from app.tools.geo import haversine_km
    best, best_d = None, max_km
    for name, d in graph().nodes(data=True):
        dist = haversine_km((lat, lon), (d["lat"], d["lon"]))
        if dist < best_d:
            best, best_d = name, dist
    return best


# ---------------------------------------------------------------- routing
def _route_from_path(path: list[str], idx: int) -> Route:
    g = graph()
    segs, km, hrs = [], 0.0, 0.0
    for a, b in zip(path, path[1:]):
        e = g.edges[a, b]
        segs.append({"from": a, "to": b, "road": e["road"], "km": e["km"], "terrain": e["terrain"],
                     "max_gvw_tonnes": e["max_gvw_tonnes"], "landslide_risk": e["landslide_risk"], "hours": e["hours"]})
        km += e["km"]
        hrs += e["hours"]
    coords = [(g.nodes[n]["lat"], g.nodes[n]["lon"]) for n in path]
    via = [n for n in path[1:-1]]
    summary = "via " + ", ".join(via) if via else f"direct via {segs[0]['road']}"
    return Route(route_id=f"offline-{idx}", provider="offline", summary=summary, distance_km=round(km, 1),
                 duration_hr=round(hrs, 1), coordinates=coords, waypoints=path, segments=segs)


def offline_routes(origin: str, destination: str, k: int = 3,
                   avoid_edges: Optional[set[frozenset]] = None, max_extra_ratio: float = 2.5) -> list[Route]:
    """k shortest (by travel time) simple paths between two gazetteer places."""
    g = graph()
    if origin not in g or destination not in g:
        raise KeyError(f"unknown place: {origin if origin not in g else destination}")
    if avoid_edges:
        g = g.copy()
        g.remove_edges_from([tuple(e) for e in avoid_edges if len(e) == 2 and g.has_edge(*tuple(e))])
    try:
        paths = list(islice(nx.shortest_simple_paths(g, origin, destination, weight="hours"), k * 3))
    except nx.NetworkXNoPath:
        return []
    routes = [_route_from_path(p, i) for i, p in enumerate(paths)]
    if not routes:
        return []
    best = routes[0].duration_hr
    routes = [r for r in routes if r.duration_hr <= best * max_extra_ratio][:k]
    for i, r in enumerate(routes):
        r.route_id = f"offline-{i}"
    return routes


def annotate_live_route(route: Route, snap_km: float = 6.0) -> Route:
    """Attach named waypoints + segment metadata to a live (ORS/OSRM) route by snapping known
    places that lie on its geometry. Lets the Analyst apply vehicle limits to live routes too."""
    g = graph()
    on_route: list[tuple[int, str]] = []
    coords = route.coordinates
    for name, d in g.nodes(data=True):
        if polyline_distance_km((d["lat"], d["lon"]), coords) <= snap_km:
            # position along the line = index of nearest vertex
            pos = min(range(len(coords)), key=lambda i: (coords[i][0] - d["lat"]) ** 2 + (coords[i][1] - d["lon"]) ** 2)
            on_route.append((pos, name))
    on_route.sort()
    names = [n for _, n in on_route]
    segs = []
    for a, b in zip(names, names[1:]):
        if g.has_edge(a, b):
            e = g.edges[a, b]
            segs.append({"from": a, "to": b, "road": e["road"], "km": e["km"], "terrain": e["terrain"],
                         "max_gvw_tonnes": e["max_gvw_tonnes"], "landslide_risk": e["landslide_risk"], "hours": e["hours"]})
    route.waypoints = names
    route.segments = segs
    if names and route.summary.startswith("route"):
        mids = names[1:-1][:4]
        route.summary = "via " + ", ".join(mids) if mids else route.summary
    return route
