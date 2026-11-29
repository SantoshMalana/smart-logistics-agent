import pytest

from app.agents.accessibility import assess_route, permits_for_states
from app.agents.common import choose_vehicle
from app.agents.planner import rule_based_parse
from app.db import InvalidTransition, get_store
from app.models import Intent, ShipmentRequest, ShipmentStatus as S
from app.tools import network
from app.tools.alerts import get_alerts


# ---------------- state machine
def test_valid_lifecycle_records_events():
    store = get_store()
    sid = store.create("Guwahati", "Tawang", "rice", 5, "normal")
    for st in (S.PLANNED, S.DISPATCHED, S.IN_TRANSIT, S.DELIVERED):
        store.transition(sid, st, actor="test")
    shp = store.get(sid)
    assert shp["status"] == "DELIVERED"
    assert [e["to"] for e in shp["events"]] == ["CREATED", "PLANNED", "DISPATCHED", "IN_TRANSIT", "DELIVERED"]


def test_invalid_transition_rejected():
    store = get_store()
    sid = store.create("Guwahati", "Tawang", "rice", 5, "normal")
    with pytest.raises(InvalidTransition):
        store.transition(sid, S.DELIVERED, actor="test")
    store.transition(sid, S.PLANNED, actor="test")
    store.transition(sid, S.DISPATCHED, actor="test")
    store.transition(sid, S.IN_TRANSIT, actor="test")
    store.transition(sid, S.DELIVERED, actor="test")
    with pytest.raises(InvalidTransition):
        store.transition(sid, S.REROUTED, actor="test")   # terminal state


# ---------------- planner parsing
@pytest.mark.parametrize("text,origin,dest,weight,priority,perishable", [
    ("Send 5 tonnes of rice from Guwahati to Tawang", "guwahati", "tawang", 5.0, "normal", False),
    ("Urgent: 800 kg of vaccines from Guwahati to Ziro", "guwahati", "ziro", 0.8, "urgent", True),
    ("critical relief 3 t food from Siliguri to Gangtok by tomorrow", "siliguri", "gangtok", 3.0, "critical", True),
    ("need to move cement Silchar Aizawl", "Silchar", "Aizawl", 2.0, "normal", False),
])
def test_rule_parser(text, origin, dest, weight, priority, perishable):
    r = rule_based_parse(text)
    assert r.intent == Intent.PLAN
    assert (r.origin.lower(), r.destination.lower()) == (origin.lower(), dest.lower())
    assert r.weight_tonnes == weight and r.priority == priority and r.perishable == perishable


def test_rule_parser_status_and_reroute():
    assert rule_based_parse("status of SHP-1A2B3C4D").intent == Intent.STATUS
    r = rule_based_parse("Please reroute shp-1a2b3c4d")
    assert r.intent == Intent.REROUTE and r.shipment_id == "SHP-1A2B3C4D"


def test_rule_parser_month():
    assert rule_based_parse("from Guwahati to Imphal in July").travel_month == 7


# ---------------- analyst / vehicle logic
def test_choose_vehicle_single_and_split():
    assert choose_vehicle(0.8, 40)["type"] == "pickup"
    assert choose_vehicle(5, 40) == {"type": "medium_truck", "trips": 1, "gvw_t": 16.0}
    v = choose_vehicle(12, 7.5)
    assert v["type"] == "light_truck" and v["trips"] == 3


def test_permits_for_ilp_states_only():
    assert permits_for_states(["Assam", "Meghalaya"], "Assam") == []
    p = permits_for_states(["Assam", "Arunachal Pradesh", "Nagaland"], "Assam")
    assert len(p) == 2 and any("Arunachal" in x for x in p)
    assert permits_for_states(["Nagaland"], "Nagaland") == []   # local crew


def test_assess_route_blocked_and_vehicle_limit():
    get_alerts().set_active("ALT-001", True)
    req = ShipmentRequest(origin="Guwahati", destination="Tawang", weight_tonnes=12)
    routes = network.offline_routes("Guwahati", "Tawang", k=3, max_extra_ratio=5)
    via_bh = next(r for r in routes if "Bhalukpong" in r.waypoints)
    a = assess_route(via_bh, req, None, "Assam", month=11)
    assert not a.accessible and a.blocked_by
    assert a.max_gvw_tonnes == 18 and "x2 trips" in a.vehicle
    assert any("Arunachal" in p for p in a.permits)
