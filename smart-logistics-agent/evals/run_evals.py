"""Golden-scenario evaluation of the agent system.

    python evals/run_evals.py            # uses whatever LLM/routing your .env configures
    python evals/run_evals.py --offline  # deterministic: mock LLM + offline router + climatology

Writes evals/report.json and prints a pass/fail table.
"""
import argparse
import asyncio
import json
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def check(res: dict, exp: dict) -> list[str]:
    fails = []
    plan = res.get("plan")
    if exp.get("error"):
        return [] if res.get("error") else ["expected an error"]
    if "refusal" in exp:
        return [] if bool(res.get("refusal")) == exp["refusal"] and not plan and not res.get("answer") \
            else [f"expected refusal, got intent={res.get('intent')}"]
    if "kb_answered" in exp:
        a = res.get("answer") or {}
        if not a:
            return [f"no knowledge answer (intent={res.get('intent')})"]
        if a.get("answered") != exp["kb_answered"]:
            fails.append(f"answered={a.get('answered')} expected {exp['kb_answered']}")
        if exp.get("answer_contains") and exp["answer_contains"] not in a.get("answer", ""):
            fails.append(f"answer lacks '{exp['answer_contains']}'")
        if exp.get("source") and exp["source"] not in [s["source"] for s in a.get("sources", [])]:
            fails.append(f"source {exp['source']} not cited")
        return fails
    if not plan:
        return [f"no plan (error={res.get('error')})"]
    rec = plan.get("recommended")
    wps = rec["route"]["waypoints"] if rec else []
    segs = {frozenset((s["from"], s["to"])) for s in rec["route"]["segments"]} if rec else set()
    permits = " ".join(plan["constraints"]["permits_required"]) if plan.get("constraints") else ""
    if "status" in exp and plan["status"] != exp["status"]:
        fails.append(f"status {plan['status']} != {exp['status']}")
    for p in exp.get("route_must_include", []):
        if p not in wps:
            fails.append(f"route missing {p}")
    for p in exp.get("route_must_avoid", []):
        if p in wps:
            fails.append(f"route should avoid {p}")
    for e in exp.get("segment_must_avoid", []):
        if frozenset(e) in segs:
            fails.append(f"route uses blocked segment {e}")
    if "permit_contains" in exp and exp["permit_contains"] not in permits:
        fails.append(f"permit '{exp['permit_contains']}' missing")
    if exp.get("no_permit") and permits:
        fails.append(f"unexpected permit: {permits}")
    if "vehicle_in" in exp and (plan.get("recommended_vehicle") or "").split(" ")[0] not in exp["vehicle_in"]:
        fails.append(f"vehicle {plan.get('recommended_vehicle')} not in {exp['vehicle_in']}")
    if "vehicle_contains" in exp and exp["vehicle_contains"] not in (plan.get("recommended_vehicle") or ""):
        fails.append(f"vehicle {plan.get('recommended_vehicle')} lacks '{exp['vehicle_contains']}'")
    if res.get("replans", 0) < exp.get("min_replans", 0):
        fails.append("expected a re-plan")
    if "warning_contains" in exp and not any(exp["warning_contains"] in w for w in plan.get("warnings", [])):
        fails.append(f"warning '{exp['warning_contains']}' missing")
    return fails


async def main(offline: bool) -> int:
    if offline:
        tmp = tempfile.mkdtemp()
        os.environ.update({"LLM_PROVIDER": "mock", "ROUTING_PROVIDERS": "offline", "WEATHER_ENABLED": "false",
                           "RAG_BACKEND": "bm25", "DATABASE_URL": f"sqlite:///{Path(tmp, 'eval.db').as_posix()}",
                           "TELEMETRY_LOG_PATH": str(Path(tmp, 'tel.jsonl')), "LOG_LEVEL": "WARNING"})
    from app.service import run_query
    from app.tools.alerts import get_alerts

    scenarios = json.loads((ROOT / "evals" / "golden_scenarios.json").read_text())
    results, passed = [], 0
    for sc in scenarios:
        get_alerts().reset()
        for aid in sc.get("activate", []):
            get_alerts().set_active(aid, True)
        for a in sc.get("add_alerts", []):
            get_alerts().add(**a)
        t0 = time.perf_counter()
        res = await run_query(sc["query"])
        ms = (time.perf_counter() - t0) * 1000
        fails = check(res, sc["expect"])
        passed += not fails
        rec = (res.get("plan") or {}).get("recommended") or {}
        results.append({"id": sc["id"], "category": sc.get("category", "planning"), "query": sc["query"],
                        "pass": not fails, "failures": fails,
                        "latency_ms": round(ms), "route": (rec.get("route") or {}).get("summary"),
                        "status": (res.get("plan") or {}).get("status")})
        print(f"{'PASS' if not fails else 'FAIL'} {sc['id']} {ms:7.0f} ms  {sc['query'][:60]:<60} {'; '.join(fails)}")
    print(f"\n{passed}/{len(scenarios)} scenarios passed ({100 * passed / len(scenarios):.0f}%)")
    for cat in sorted({r["category"] for r in results}):
        rs = [r for r in results if r["category"] == cat]
        print(f"  {cat:<12} {sum(r['pass'] for r in rs)}/{len(rs)}")
    (ROOT / "evals" / "report.json").write_text(json.dumps({"passed": passed, "total": len(scenarios),
                                                            "results": results}, indent=2))
    return 0 if passed == len(scenarios) else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    sys.exit(asyncio.run(main(ap.parse_args().offline)))
