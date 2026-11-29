"""Weather tool: Open-Meteo forecast (free, no key) with a seasonal-climatology fallback."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

import httpx

from app.config import get_settings
from app.models import Location, WeatherRisk
from app.resilience import CircuitBreaker, TTLCache, retry_async, with_fallbacks
from app.telemetry import aspan

OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
breaker = CircuitBreaker("open-meteo")
_cache = TTLCache(ttl_s=3600)

HIGH_ALTITUDE = {"Tawang", "Sela Pass", "Sela Tunnel", "Dirang", "Bomdila", "Gangtok", "Ziro"}


def _risk(precip_mm: float, snow_cm: float) -> str:
    if precip_mm >= 50 or snow_cm >= 5:
        return "high"
    if precip_mm >= 20 or snow_cm >= 1:
        return "medium"
    return "low"


async def _open_meteo(locs: list[Location]) -> list[WeatherRisk]:
    params = {
        "latitude": ",".join(f"{l.lat:.4f}" for l in locs),
        "longitude": ",".join(f"{l.lon:.4f}" for l in locs),
        "daily": "precipitation_sum,snowfall_sum",
        "forecast_days": 2,
        "timezone": "Asia/Kolkata",
    }
    async with httpx.AsyncClient(timeout=get_settings().http_timeout_s) as c:
        r = await c.get(OPEN_METEO, params=params)
        r.raise_for_status()
        data = r.json()
    items = data if isinstance(data, list) else [data]
    out = []
    for loc, it in zip(locs, items):
        daily = it.get("daily", {})
        p = max([x or 0 for x in daily.get("precipitation_sum", [0])] or [0])
        sn = max([x or 0 for x in daily.get("snowfall_sum", [0])] or [0])
        out.append(WeatherRisk(location=loc.name, precipitation_mm=round(p, 1), snowfall_cm=round(sn, 1),
                               risk=_risk(p, sn), source="open-meteo"))
    return out


def climatology(locs: list[Location], month: Optional[int] = None) -> list[WeatherRisk]:
    """Offline fallback: typical risk by month for the North East (monsoon Jun-Sep, snow Dec-Feb at altitude)."""
    m = month or datetime.now().month
    out = []
    for l in locs:
        if m in (6, 7, 8):
            risk, p = "high", 60.0
        elif m in (5, 9):
            risk, p = "medium", 30.0
        else:
            risk, p = "low", 5.0
        snow = 0.0
        if l.name in HIGH_ALTITUDE and m in (12, 1, 2):
            risk, snow = "high" if l.name in {"Sela Pass", "Tawang"} else "medium", 4.0
        out.append(WeatherRisk(location=l.name, precipitation_mm=p, snowfall_cm=snow, risk=risk, source="climatology"))
    return out


async def get_weather(locs: list[Location], month: Optional[int] = None) -> tuple[list[WeatherRisk], str]:
    if not locs:
        return [], "none"
    async with aspan("tool", "weather", n=len(locs)) as sp:
        if month is not None or not get_settings().weather_enabled:
            sp.set(provider="climatology")
            return climatology(locs, month), "climatology"
        key = tuple((l.name, round(l.lat, 2), round(l.lon, 2)) for l in locs)
        if (hit := _cache.get(key)) is not None:
            sp.set(provider="open-meteo", cache="hit")
            return hit, "open-meteo"
        res = await with_fallbacks("weather", [
            ("open-meteo", lambda: retry_async(lambda: breaker.call(lambda: _open_meteo(locs)), name="open-meteo",
                                               attempts=2, timeout=get_settings().http_timeout_s + 2)),
            ("climatology", lambda: _async(climatology(locs))),
        ])
        if res.provider == "open-meteo":
            _cache.set(key, res.value)
        sp.set(provider=res.provider)
        return res.value, res.provider


async def _async(v):
    return v
