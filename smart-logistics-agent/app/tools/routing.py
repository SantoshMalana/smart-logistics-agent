"""Routing tool: OpenRouteService (HGV profile) -> OSRM -> offline NE graph.

Each live provider is wrapped in retry + timeout + circuit breaker, and results are cached.
If every live provider fails, the offline graph router always answers.
"""
from __future__ import annotations

from typing import Optional

import httpx

from app.config import get_settings
from app.models import Location, Route
from app.resilience import CircuitBreaker, NotConfiguredError, TTLCache, retry_async, with_fallbacks
from app.telemetry import aspan
from app.tools import network
from app.tools.geo import downsample

ORS_URL = "https://api.openrouteservice.org/v2/directions/driving-hgv/geojson"

breakers = {"ors": CircuitBreaker("ors"), "osrm": CircuitBreaker("osrm")}
_cache = TTLCache(ttl_s=1800)


async def _ors(o: Location, d: Location, k: int) -> list[Route]:
    s = get_settings()
    key = s.ors_api_key.get_secret_value()
    if not key:
        raise NotConfiguredError("ORS_API_KEY not configured")
    body = {"coordinates": [[o.lon, o.lat], [d.lon, d.lat]], "instructions": False}
    if k > 1:
        body["alternative_routes"] = {"target_count": k, "share_factor": 0.6, "weight_factor": 1.6}
    async with httpx.AsyncClient(timeout=s.http_timeout_s) as c:
        r = await c.post(ORS_URL, json=body, headers={"Authorization": key})
        if r.status_code == 400 and "alternative" in r.text.lower() and k > 1:
            body.pop("alternative_routes", None)       # ORS limits alternatives on long routes
            r = await c.post(ORS_URL, json=body, headers={"Authorization": key})
        r.raise_for_status()
        data = r.json()
    routes = []
    for i, f in enumerate(data.get("features", [])):
        sm = f["properties"]["summary"]
        coords = [(c[1], c[0]) for c in f["geometry"]["coordinates"]]
        routes.append(Route(route_id=f"ors-{i}", provider="ors", summary=f"route {i + 1}",
                            distance_km=round(sm.get("distance", 0) / 1000, 1),
                            duration_hr=round(sm.get("duration", 0) / 3600, 1),
                            coordinates=downsample(coords)))
    if not routes:
        raise RuntimeError("ORS returned no routes")
    return routes


async def _osrm(o: Location, d: Location, k: int) -> list[Route]:
    s = get_settings()
    url = f"{s.osrm_base_url}/route/v1/driving/{o.lon},{o.lat};{d.lon},{d.lat}"
    params = {"alternatives": "true" if k > 1 else "false", "overview": "simplified", "geometries": "geojson"}
    async with httpx.AsyncClient(timeout=s.http_timeout_s, headers={"User-Agent": "smart-logistics-agent/1.0"}) as c:
        r = await c.get(url, params=params)
        r.raise_for_status()
        data = r.json()
    if data.get("code") != "Ok":
        raise RuntimeError(f"OSRM error: {data.get('code')}")
    routes = []
    for i, rt in enumerate(data.get("routes", [])[:k]):
        coords = [(c[1], c[0]) for c in rt["geometry"]["coordinates"]]
        # OSRM public server uses a car profile; trucks in hills are ~35% slower
        routes.append(Route(route_id=f"osrm-{i}", provider="osrm", summary=f"route {i + 1}",
                            distance_km=round(rt["distance"] / 1000, 1),
                            duration_hr=round(rt["duration"] / 3600 * 1.35, 1),
                            coordinates=downsample(coords)))
    return routes


async def _offline(o: Location, d: Location, k: int, avoid: Optional[set[frozenset]] = None) -> list[Route]:
    on = o.name if o.name in network.graph() else network.nearest_node(o.lat, o.lon)
    dn = d.name if d.name in network.graph() else network.nearest_node(d.lat, d.lon)
    if not on or not dn:
        raise RuntimeError("origin/destination not covered by the offline network")
    return network.offline_routes(on, dn, k=k, avoid_edges=avoid)


async def get_routes(origin: Location, destination: Location, k: Optional[int] = None,
                     avoid_edges: Optional[set[frozenset]] = None) -> tuple[list[Route], str, dict]:
    """Return (routes, provider_used, provider_errors).

    When `avoid_edges` is given (re-planning around blocked roads) we go straight to the offline graph,
    because public routing APIs cannot be told about our road-closure data.
    """
    s = get_settings()
    k = k or s.max_candidate_routes
    async with aspan("tool", "routing", origin=origin.name, destination=destination.name) as sp:
        if avoid_edges:
            routes = await _offline(origin, destination, k, avoid_edges)
            sp.set(provider="offline", replan=True, n_routes=len(routes))
            return routes, "offline", {}

        cache_key = (round(origin.lat, 3), round(origin.lon, 3), round(destination.lat, 3), round(destination.lon, 3), k)
        cached = _cache.get(cache_key)
        if cached:
            sp.set(provider=cached[1], cache="hit")
            return cached[0], cached[1], {}

        providers = []
        for p in s.provider_list:
            if p == "ors":
                providers.append(("ors", lambda: retry_async(lambda: breakers["ors"].call(lambda: _ors(origin, destination, k)),
                                                             name="ors", attempts=2, timeout=s.http_timeout_s + 3)))
            elif p == "osrm":
                providers.append(("osrm", lambda: retry_async(lambda: breakers["osrm"].call(lambda: _osrm(origin, destination, k)),
                                                              name="osrm", attempts=2, timeout=s.http_timeout_s + 3)))
            elif p == "offline":
                providers.append(("offline", lambda: _offline(origin, destination, k)))
        try:
            res = await with_fallbacks("routing", providers)
        except Exception:
            stale = _cache.get(cache_key, allow_stale=True)
            if stale:
                sp.set(provider=stale[1], cache="stale")
                return stale[0], stale[1] + "(cached)", {"all": "live providers failed; served stale cache"}
            raise
        routes = res.value
        if res.provider in ("ors", "osrm"):
            routes = [network.annotate_live_route(r) for r in routes]
        _cache.set(cache_key, (routes, res.provider))
        sp.set(provider=res.provider, n_routes=len(routes), degraded=res.degraded)
        return routes, res.provider, res.errors
