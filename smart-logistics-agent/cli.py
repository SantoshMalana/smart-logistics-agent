"""Terminal demo:  python cli.py "Send 5 tonnes of rice from Guwahati to Tawang"
Add --landslide to activate the simulated NH-13 landslide first, --trace to print telemetry."""
import argparse
import asyncio
import json
import os

os.environ.setdefault("LOG_LEVEL", "WARNING")   # keep the terminal readable; full logs go to logs/telemetry.jsonl

from app.service import run_query  # noqa: E402
from app.tools.alerts import get_alerts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="?", default="Send 5 tonnes of rice from Guwahati to Tawang")
    ap.add_argument("--landslide", action="store_true", help="activate simulated landslide ALT-001 on NH-13")
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.landslide:
        get_alerts().set_active("ALT-001", True)
    res = asyncio.run(run_query(args.query))
    if args.json:
        print(json.dumps(res, indent=2, default=str))
        return

    print("\n=== Agent conversation ===")
    for m in res.get("agent_log", []):
        print(f"[{m['from']} -> {m['to']}] {m['message']}")
    if res.get("error"):
        print("\nERROR:", res["error"])
    plan = res.get("plan")
    if plan:
        print(f"\n=== Plan {plan['shipment_id']} : {plan['status']} ===")
        print(plan["narrative"])
        print("\nCandidates:")
        for a in ([plan["recommended"]] if plan["recommended"] else []) + plan["alternatives"]:
            flag = "OK " if a["accessible"] else "BLOCKED"
            print(f"  {flag} {a['route']['summary']:<70} {a['route']['distance_km']:>6} km "
                  f"{a['route']['duration_hr']:>5} h risk={a['risk_score']} {a['vehicle']} {a['blocked_by'] or ''}")
    if res.get("status_result"):
        print(json.dumps(res["status_result"], indent=2, default=str)[:2000])
    if res.get("warnings"):
        print("\nWarnings:", *res["warnings"], sep="\n  ")
    if args.trace:
        print("\n=== Trace ===")
        for e in res.get("trace", []):
            print(f"  {e['kind']:<8} {e['name']:<40} {e.get('status', ''):<6} {e.get('duration_ms', '')}")


if __name__ == "__main__":
    main()
