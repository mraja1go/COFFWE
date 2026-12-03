"""Daily status and health of every animal, hive, machine and worker.

Most of this is already *in* the simulation -- each cow's lactation and treatments,
each colony's strength and stores, each machine's wear and breakdowns, each picker's
kilos -- spread over several logs. This module reads those logs and writes one row
per entity per day in a single shape the twin can show and follow over time:

    day, entity (e.g. "animal:C04"), status, health (0-1), detail (a small dict)

Health scores, all 0-1:
  * cow    1 healthy; 0.6 under treatment (milk withdrawn); 0.45 on the day of illness
  * hive   colony strength (frames of bees, 8 = full) and honey stores; 0 when empty
  * machine  reliability: the Weibull chance it survives its current wear without a
             breakdown -- exp(-(usage/eta)^k); 0 when broken, 0.5 in maintenance
  * worker 1 at work; 0.4 off sick (not a health record -- attendance, for the twin)
"""

import math
from datetime import date, timedelta

import numpy as np

from coffwe.estate_data import hive_specs, worker_specs
from coffwe.sim.machines import wear_model

WORKPLACE = {
    "manager": "LAB",
    "lab_technician": "LAB",
    "processing_operator": "PROC",
    "mechanic": "WORKSHOP",
    "nursery_keeper": "NURSERY",
    "livestock_keeper": "COWSHED",
    "driver": "WORKSHOP",
    "watchman": "HOUSING",
    "supervisor": "PROC",
}
ACTIVITY = {
    "manager": "running the estate",
    "lab_technician": "lab work",
    "processing_operator": "processing",
    "mechanic": "repairs and servicing",
    "nursery_keeper": "nursery",
    "livestock_keeper": "cattle and bees",
    "driver": "driving",
    "watchman": "on watch",
    "supervisor": "supervising",
}
SEVEN_DAY_ROLES = {"watchman", "livestock_keeper"}  # animals and security don't take Sundays
SICK_PER_DAY = 0.02
LOW_STORES_KG = 0.6  # an Apis cerana colony normally holds 1-2 kg; below this it's hungry
LEAVE_PER_DAY = 0.012
BLOCK_CODES = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10")


def worker_days(
    rng, start: date, end: date, batches, scouting: list[dict], day_off: int = 6
) -> list[dict]:
    """Where each worker was each day and what they did."""
    picked: dict[tuple[date, str], tuple[str, float]] = {}
    for b in batches:
        for w, kg in b.picks:
            prev = picked.get((b.harvested_on, w), (b.block_code, 0.0))
            picked[(b.harvested_on, w)] = (prev[0], prev[1] + kg)
    scouted: dict[tuple[date, str], str] = {}
    for s in scouting:
        if s["observer"] not in ("pickers", "tracing gang"):
            scouted.setdefault((s["day"], s["observer"]), s["tag"].split("-")[0])
    picking_blocks: dict[date, str] = {}
    for b in batches:
        picking_blocks.setdefault(b.harvested_on, b.block_code)

    rows = []
    staff = worker_specs()
    for d in range((end - start).days):
        day = start + timedelta(days=d)
        for w in staff:
            if day < w.hired_on or (w.contract_ends_on and day > w.contract_ends_on):
                continue  # not on the estate's roll that day
            row = {"day": day, "worker_code": w.code, "role": w.role, "kg_picked": 0.0}
            if (day, w.code) in picked:
                block, kg = picked[(day, w.code)]
                row |= {
                    "status": "at work",
                    "activity": "picking",
                    "location": block,
                    "kg_picked": round(kg, 1),
                }
            elif (day, w.code) in scouted:
                row |= {
                    "status": "at work",
                    "activity": "pest scouting",
                    "location": scouted[(day, w.code)],
                }
            elif day.weekday() == day_off and w.role not in SEVEN_DAY_ROLES:
                row |= {
                    "status": "day off",
                    "activity": "",
                    "location": "HOUSING" if w.housed_on_site else "away",
                }
            elif (u := rng.random()) < SICK_PER_DAY:
                row |= {
                    "status": "sick",
                    "activity": "",
                    "location": "HOUSING" if w.housed_on_site else "away",
                }
            elif u < SICK_PER_DAY + LEAVE_PER_DAY:
                row |= {"status": "on leave", "activity": "", "location": "away"}
            elif w.role in ("picker", "field_worker"):
                block = BLOCK_CODES[int(rng.integers(0, len(BLOCK_CODES)))]
                row |= {
                    "status": "at work",
                    "activity": "field work (weeding, pruning, mulching)",
                    "location": block,
                }
            elif w.role == "supervisor" and day in picking_blocks:
                row |= {
                    "status": "at work",
                    "activity": "supervising picking",
                    "location": picking_blocks[day],
                }
            else:
                row |= {
                    "status": "at work",
                    "activity": ACTIVITY[w.role],
                    "location": WORKPLACE[w.role],
                }
            rows.append(row)
    return rows


def entity_days(
    herd_rows: list[dict],
    health_events: list[dict],
    bee_daily: list[dict],
    colonies: list,
    machine_daily: list[dict],
) -> list[dict]:
    rows: list[dict] = []

    # --- cattle
    ill: dict[str, list[date]] = {}
    for e in health_events:
        if e["event_type"] == "illness":
            ill.setdefault(e["cattle_code"], []).append(e["day"])
    for r in herd_rows:
        day = r["date"].date() if hasattr(r["date"], "date") else r["date"]
        code = r["cattle_code"]
        sick_today = any(0 <= (day - d).days < 2 for d in ill.get(code, []))
        if sick_today:
            status, health = "ill", 0.45
        elif r.get("in_treatment"):
            status, health = "under treatment", 0.6
        elif r["lactating"]:
            status, health = "milking", 1.0
        elif r["pregnant"]:
            status, health = "pregnant (dry)", 1.0
        else:
            status, health = "healthy", 1.0
        rows.append(
            {
                "day": day,
                "entity": f"animal:{code}",
                "status": status,
                "health": health,
                "detail": {
                    "lactating": r["lactating"],
                    "pregnant": r["pregnant"],
                    "days_in_milk": r["days_in_milk"],
                    "weight_kg": r["weight_kg"],
                },
            }
        )

    # --- hives (a day with no living colony in a hive = an empty hive)
    alive: dict[tuple[date, str], dict] = {(r["day"], r["hive_code"]): r for r in bee_daily}
    days = sorted({d for d, _ in alive})
    ended = {}
    for c in colonies:
        if c.ended_on:
            ended.setdefault(c.hive_code, []).append((c.ended_on, c.end_reason))
    for day in days:
        for h in hive_specs():
            r = alive.get((day, h.code))
            if r is None:
                why = [reason for d, reason in sorted(ended.get(h.code, [])) if d <= day]
                rows.append(
                    {
                        "day": day,
                        "entity": f"hive:{h.code}",
                        "status": "empty",
                        "health": 0.0,
                        "detail": {"last_colony": why[-1] if why else "never occupied"},
                    }
                )
                continue
            strength, stores = r["strength_frames"], r["stores_kg"]
            health = float(np.clip(strength / 8, 0, 1) * np.clip(0.6 + stores / 10, 0, 1))
            status = (
                "weak"
                if strength < 3
                else "low stores"
                if stores < LOW_STORES_KG
                else "strong"
                if strength >= 6
                else "fair"
            )
            rows.append(
                {
                    "day": day,
                    "entity": f"hive:{h.code}",
                    "status": status,
                    "health": round(health, 3),
                    "detail": {"strength_frames": strength, "stores_kg": stores},
                }
            )

    # --- machines: reliability from wear since the last service
    first = days[0] if days else None
    for r in machine_daily:
        if first and r["day"] < first:
            continue
        m = wear_model(r["asset_code"])
        reliability = math.exp(-((r["usage_since_service"] / m.eta) ** m.k))
        health = {"operational": reliability, "faulty": 0.0, "maintenance": 0.5}.get(
            r["status"], 0.5
        )
        rows.append(
            {
                "day": r["day"],
                "entity": f"asset:{r['asset_code']}",
                "status": r["status"],
                "health": round(health, 3),
                "detail": {
                    "usage_since_service": r["usage_since_service"],
                    "unit": m.unit,
                    "wear_pct": round(100 * r["usage_since_service"] / m.eta, 1),
                },
            }
        )
    return rows


def worker_entity_rows(worker_rows: list[dict]) -> list[dict]:
    """worker_daily rows in the common entity shape."""
    health = {"at work": 1.0, "day off": 1.0, "on leave": 1.0, "sick": 0.4}
    return [
        {
            "day": r["day"],
            "entity": f"worker:{r['worker_code']}",
            "status": r["status"],
            "health": health.get(r["status"], 1.0),
            "detail": {
                "activity": r["activity"],
                "location": r["location"],
                "kg_picked": r["kg_picked"],
                **{
                    k: r[k]
                    for k in (
                        "started",
                        "ended",
                        "worked_min",
                        "break_min",
                        "baskets",
                        "distance_m",
                    )
                    if k in r
                },
            },
        }
        for r in worker_rows
    ]


def agent_worker_row(rec: dict, day: date) -> dict:
    """A worker's day as lived by the agent (live estate) -> the worker_daily shape."""
    absent = rec.get("absent")
    status = (
        absent
        if absent in ("day off", "sick", "on leave")
        else ("at work" if rec.get("started") else "not needed")
    )
    row = {
        "day": day,
        "worker_code": rec["worker_code"],
        "role": rec["role"],
        "status": status,
        "activity": "" if absent else rec.get("job", "work"),
        "location": rec.get("where") or "away",
        "kg_picked": rec.get("kg", 0.0),
    }
    for k in ("started", "ended", "worked_min", "break_min", "baskets", "distance_m"):
        if rec.get(k) is not None:
            row[k] = rec[k]
    return row
