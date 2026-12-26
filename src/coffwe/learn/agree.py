# ruff: noqa: E501
"""Phase 6 M1: does the fast harness decide as the full system does?

A full run (Phase 5's stepped-clock brains arm) and a harness run of the same seed, started at
the same moment, with the brains switched on at the same moment, are compared on

  decisions   every order the brains sent, day by day: crews (pickers per block), irrigation
              (block and mm), sprays and gleaning (block, product), services, hive work
  outcomes    the Phase 5 scorecard (harvest, borer, water stress, money ...), over the same days

The harness is used for a decision only where the two agree (plan, "fast harness").

    uv run python -m coffwe.learn agree 4242
"""

import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[3]
FULL = {4242: "coffwe_p5_brains", 5151: "coffwe_p5_brains_s5151", 6262: "coffwe_p5_brains_s6262"}
ORDERS = """
SELECT (start_at AT TIME ZONE 'Asia/Kolkata')::date, params FROM control_log
WHERE kind = 'order' AND note LIKE '%%brain%%' AND start_at::date BETWEEN %s AND %s
"""


def _url(db: str) -> str:
    from coffwe.feed.ingest import psycopg_url
    from coffwe.validate.run import db_url

    return psycopg_url(db_url(db))


def orders(db: str, d0: date, d1: date) -> dict[str, dict]:
    """kind -> {(day, block / asset / hive, detail): amount}."""
    out: dict[str, dict] = defaultdict(dict)
    with psycopg.connect(_url(db)) as c:
        for day, p in c.execute(ORDERS, (d0, d1)).fetchall():
            a = p.get("action")
            if a == "pick":
                out["pick"][(day, p["block"])] = out["pick"].get((day, p["block"]), 0) + int(
                    p.get("pickers", 0)
                )
            elif a == "irrigate":
                out["irrigate"][(day, p["block"])] = float(p.get("mm", 0))
            elif a in ("spray", "glean"):
                out[a][(day, p["block"], p.get("product", ""))] = 1
            elif a == "service":
                out["service"][(day, p["asset"])] = 1
            elif a == "hive":
                out["hive"][(day, p["hive"], p.get("do", ""))] = 1
    return out


def _match(a: dict, b: dict, slack_days: int = 0) -> dict:
    """How many of each side's items the other has (within slack_days for the day)."""

    def near(k, other):
        day, *rest = k
        return any(
            (day + timedelta(days=d), *rest) in other for d in range(-slack_days, slack_days + 1)
        )

    both = sum(1 for k in a if near(k, b))
    return {
        "full": len(a),
        "harness": len(b),
        "full_found_in_harness": both,
        "harness_found_in_full": sum(1 for k in b if near(k, a)),
    }


def compare(seed: int, harness_db: str, d0: date, d1: date) -> dict:
    full, fast = orders(FULL[seed], d0, d1), orders(harness_db, d0, d1)
    report: dict = {"seed": seed, "window": [str(d0), str(d1)], "decisions": {}}
    # crews: pickers per day (the estate's total), and per block-day
    days = sorted({d for d, _ in full["pick"]} | {d for d, _ in fast["pick"]})
    tot_f = [sum(v for (d, _), v in full["pick"].items() if d == x) for x in days]
    tot_h = [sum(v for (d, _), v in fast["pick"].items() if d == x) for x in days]
    keys = set(full["pick"]) | set(fast["pick"])
    same_block = sum(1 for k in keys if k in full["pick"] and k in fast["pick"])
    import numpy as np

    report["decisions"]["pick"] = {
        "picker_days": [sum(tot_f), sum(tot_h)],
        "daily_total_correlation": round(float(np.corrcoef(tot_f, tot_h)[0, 1]), 3)
        if len(days) > 2
        else None,
        "block_days_with_a_crew": [len(full["pick"]), len(fast["pick"])],
        "block_days_in_both": same_block,
    }
    report["decisions"]["irrigate"] = _match(full["irrigate"], fast["irrigate"], 1) | {
        "mm": [round(sum(full["irrigate"].values())), round(sum(fast["irrigate"].values()))]
    }
    for kind, slack in (("spray", 3), ("glean", 7), ("service", 3), ("hive", 3)):
        report["decisions"][kind] = _match(full[kind], fast[kind], slack)
    # outcomes: the Phase 5 scorecard on both
    from coffwe.brains import evaluate as E

    keep = E._url
    try:
        E._url = lambda arm: _url(FULL[seed] if arm == "full" else harness_db)
        m_full, m_fast = E.measure("full", d0, d1), E.measure("fast", d0, d1)
    finally:
        E._url = keep
    report["outcomes"] = {
        k: [m_full[k], m_fast[k]]
        for k in (
            "picked_kg",
            "picked_share",
            "picker_days",
            "borer_mean",
            "borer_peak",
            "pump_hours",
            "stress_block_days",
            "beauveria_kg",
            "honey_kg",
            "breakdowns",
            "services",
            "margin_rs",
        )
        if k in m_full
    }
    return report


def main(seed: int) -> Path:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    d0, d1 = (
        date(2026, 12, 29),
        date(2027, 4, 3),
    )  # (the Phase 5 window, after the brains took over)
    r = compare(seed, f"coffwe_h_agree_s{seed}", d0, d1)
    out = ROOT / "data" / "harness" / f"agree-s{seed}.json"
    out.write_text(json.dumps(r, indent=1, default=str))
    return out
