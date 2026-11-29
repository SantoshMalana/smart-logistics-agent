"""Live providers (ORS, OSRM, Open-Meteo) tested against mocked HTTP responses in their real formats."""
import httpx
import pytest
from pydantic import SecretStr

from app.config import get_settings
from app.tools import network, routing, weather

REAL_CLIENT = httpx.AsyncClient


def mock_client(handler):
    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return REAL_CLIENT(*args, transport=httpx.MockTransport(handler), **kwargs)
    return factory


G, T = network.resolve_place("Guwahati"), network.resolve_place("Tezpur")
LINE = [[91.7362, 26.1445], [92.35, 26.50], [92.80, 26.6338]]   # lon,lat via Orang


async def test_ors_response_parsed_and_annotated(monkeypatch):
    def handler(req: httpx.Request):
        assert req.headers["Authorization"] == "ors-test"
        return httpx.Response(200, json={"features": [{
            "geometry": {"coordinates": LINE},
            "properties": {"summary": {"distance": 190000, "duration": 14400}}}]})

    monkeypatch.setattr(routing.httpx, "AsyncClient", mock_client(handler))
    monkeypatch.setattr(get_settings(), "ors_api_key", SecretStr("ors-test"))
    monkeypatch.setattr(get_settings(), "routing_providers", "ors,offline")
    routes, provider, errors = await routing.get_routes(G, T, k=1)
    assert provider == "ors" and not errors
    r = routes[0]
    assert r.distance_km == 190.0 and r.duration_hr == 4.0
    assert r.waypoints == ["Guwahati", "Orang", "Tezpur"]          # snapped to the NE network
    assert [s["road"] for s in r.segments] == ["NH-15", "NH-15"]


async def test_osrm_response_parsed(monkeypatch):
    def handler(req: httpx.Request):
        return httpx.Response(200, json={"code": "Ok", "routes": [
            {"distance": 190000, "duration": 10800, "geometry": {"coordinates": LINE}}]})

    monkeypatch.setattr(routing.httpx, "AsyncClient", mock_client(handler))
    monkeypatch.setattr(get_settings(), "routing_providers", "osrm,offline")
    routes, provider, _ = await routing.get_routes(G, T, k=2)
    assert provider == "osrm" and routes[0].duration_hr == round(3 * 1.35, 1)


async def test_ors_http_500_falls_back_and_opens_circuit(monkeypatch):
    def handler(req):
        return httpx.Response(500, json={"error": "boom"})

    monkeypatch.setattr(routing.httpx, "AsyncClient", mock_client(handler))
    monkeypatch.setattr(get_settings(), "ors_api_key", SecretStr("ors-test"))
    monkeypatch.setattr(get_settings(), "routing_providers", "ors,offline")
    routes, provider, errors = await routing.get_routes(G, T)
    assert provider == "offline" and "ors" in errors
    routing._cache.clear()
    await routing.get_routes(G, T)       # more failures -> breaker opens
    assert routing.breakers["ors"].state == "open"


async def test_open_meteo_parsed(monkeypatch):
    def handler(req):
        return httpx.Response(200, json=[
            {"daily": {"precipitation_sum": [12.0, 64.5], "snowfall_sum": [0, 0]}},
            {"daily": {"precipitation_sum": [0.0, 1.0], "snowfall_sum": [0, 6.0]}}])

    monkeypatch.setattr(weather.httpx, "AsyncClient", mock_client(handler))
    monkeypatch.setattr(get_settings(), "weather_enabled", True)
    w, src = await weather.get_weather([G, network.resolve_place("Tawang")])
    assert src == "open-meteo"
    assert w[0].risk == "high" and w[0].precipitation_mm == 64.5
    assert w[1].risk == "high" and w[1].snowfall_cm == 6.0
