"""Geocoding: local NE gazetteer first, then OpenRouteService geocoder (restricted to the NE bounding box)."""
from __future__ import annotations

import difflib
from typing import Optional

import httpx

from app.config import get_settings
from app.models import Location
from app.resilience import retry_async
from app.telemetry import aspan
from app.tools.network import resolve_place

ORS_GEOCODE = "https://api.openrouteservice.org/geocode/search"
# lon/lat bounding box covering the North Eastern Region + Siliguri corridor
NE_BBOX = {"boundary.rect.min_lon": 88.0, "boundary.rect.min_lat": 21.9,
           "boundary.rect.max_lon": 97.5, "boundary.rect.max_lat": 29.5}


async def _ors_geocode(text: str) -> Optional[Location]:
    key = get_settings().ors_api_key.get_secret_value()
    if not key:
        return None
    params = {"api_key": key, "text": text, "size": 1, **NE_BBOX}
    async with httpx.AsyncClient(timeout=get_settings().http_timeout_s) as c:
        r = await c.get(ORS_GEOCODE, params=params)
        r.raise_for_status()
        feats = r.json().get("features", [])
    if not feats:
        return None
    f = feats[0]
    lon, lat = f["geometry"]["coordinates"]
    props = f.get("properties", {})
    name = props.get("name", text)
    # guardrail: accept only results inside the NE bounding box whose name really matches the query
    inside = NE_BBOX["boundary.rect.min_lat"] <= lat <= NE_BBOX["boundary.rect.max_lat"] and \
        NE_BBOX["boundary.rect.min_lon"] <= lon <= NE_BBOX["boundary.rect.max_lon"]
    similar = difflib.SequenceMatcher(None, text.lower(), name.lower()).ratio() >= 0.75 or \
        text.lower() in name.lower()
    if not (inside and similar):
        return None
    return Location(name=name, lat=lat, lon=lon, state=props.get("region", ""))


async def geocode(text: Optional[str]) -> Optional[Location]:
    if not text:
        return None
    async with aspan("tool", "geocode", query=text[:60]) as sp:
        loc = resolve_place(text)
        if loc:
            sp.set(source="gazetteer")
            return loc
        try:
            loc = await retry_async(lambda: _ors_geocode(text), name="ors-geocode", attempts=2, timeout=10)
        except Exception:
            loc = None
        sp.set(source="ors" if loc else "not_found")
        return loc
