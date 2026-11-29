from app.config import get_settings
from app.rag.store import KnowledgeBase
from app.telemetry import current_trace
from app.tools import network, routing
from app.tools.alerts import get_alerts
from app.tools.weather import climatology, get_weather


def test_gazetteer_exact_alias_and_fuzzy():
    assert network.resolve_place("Guwahati").name == "Guwahati"
    assert network.resolve_place("gauhati").name == "Guwahati"
    assert network.resolve_place("Guwahti").name == "Guwahati"
    assert network.resolve_place("Mars") is None


def test_find_places_in_text_keeps_order():
    assert network.find_places_in_text("from Guwahati to Sela Pass then Ziro") == ["Guwahati", "Sela Pass", "Ziro"]


def test_offline_routes_sorted_by_time():
    routes = network.offline_routes("Guwahati", "Tawang", k=3)
    assert len(routes) >= 2
    assert routes[0].duration_hr <= routes[1].duration_hr
    assert routes[0].waypoints[0] == "Guwahati" and routes[0].waypoints[-1] == "Tawang"


def test_offline_routes_avoid_edges():
    routes = network.offline_routes("Guwahati", "Tawang", k=3, avoid_edges={frozenset(("Bhalukpong", "Bomdila"))})
    for r in routes:
        pairs = {frozenset((s["from"], s["to"])) for s in r.segments}
        assert frozenset(("Bhalukpong", "Bomdila")) not in pairs


def test_alert_matches_only_affected_routes():
    svc = get_alerts()
    svc.set_active("ALT-001", True)
    routes = network.offline_routes("Guwahati", "Tawang", k=3, max_extra_ratio=5)
    via_bhalukpong = [r for r in routes if "Bhalukpong" in r.waypoints]
    via_kalaktang = network.offline_routes("Guwahati", "Tawang", k=3,
                                           avoid_edges={frozenset(("Bhalukpong", "Bomdila"))})
    assert via_bhalukpong and all("ALT-001" in [a.alert_id for a in svc.for_route(r)] for r in via_bhalukpong)
    assert all("ALT-001" not in [a.alert_id for a in svc.for_route(r)] for r in via_kalaktang)


async def test_routing_falls_back_to_offline(monkeypatch):
    async def down(*a, **k):
        raise ConnectionError("provider down")

    monkeypatch.setattr(routing, "_ors", down)
    monkeypatch.setattr(routing, "_osrm", down)
    monkeypatch.setattr(get_settings(), "routing_providers", "ors,osrm,offline")
    o, d = network.resolve_place("Guwahati"), network.resolve_place("Shillong")
    routes, provider, errors = await routing.get_routes(o, d)
    assert provider == "offline" and routes
    assert set(errors) == {"ors", "osrm"}
    assert any(e["kind"] == "fallback" and e["name"] == "routing" for e in current_trace())


async def test_routing_uses_cache_on_second_call():
    o, d = network.resolve_place("Guwahati"), network.resolve_place("Shillong")
    await routing.get_routes(o, d)
    await routing.get_routes(o, d)
    tool_spans = [e for e in current_trace() if e["kind"] == "tool" and e["name"] == "routing"]
    assert tool_spans[-1].get("cache") == "hit"


def test_climatology_monsoon_and_snow():
    tawang = network.resolve_place("Tawang")
    assert climatology([tawang], month=7)[0].risk == "high"
    jan = climatology([tawang], month=1)[0]
    assert jan.risk == "high" and jan.snowfall_cm > 0


async def test_weather_disabled_uses_climatology():
    w, src = await get_weather([network.resolve_place("Guwahati")])
    assert src == "climatology" and len(w) == 1


def test_rag_finds_permit_document():
    kb = KnowledgeBase(backend="bm25")
    hits = kb.search("inner line permit Arunachal Pradesh driver", k=3)
    assert hits and hits[0]["source"] == "01_permits_ilp.md"
    assert kb.search("snow Sela Pass winter", k=1)[0]["source"] == "03_seasonal_risks.md"
