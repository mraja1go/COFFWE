"""The advisor: turns what the estate knows into recommended actions (twin side).

It reads only what a real estate would have -- the scouts' records, the sensors, the
lab's soil tests, the maintenance log and the beekeeper's records -- as of the estate's
"today" (never the simulator's truth), applies simple, explainable rules, and looks up
what to do in the knowledge base (knowledge.py). Every recommendation carries its
evidence (the numbers and dates it rests on) and actions you can send as orders.

This is a first, rule-based "brain" -- Phase 5 grows it (more rules, costs and
benefits, priorities); Phase 6 adds learned models.
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta

import psycopg

from coffwe.estate_data import BLOCKS
from coffwe.twin.health import IST
from coffwe.twin.knowledge import KB

SCOUT_WINDOW = timedelta(days=14)
RUST_ACT, RUST_URGENT = 0.10, 0.25  # share of graded Arabica bushes with moderate+ rust
BORER_ACT, BORER_URGENT = 0.05, 0.15  # mean share of sampled berries bored
DRY_ACT, DRY_URGENT = 0.13, 0.11  # field-station soil moisture (m3/m3)
SUFFICIENT = {
    "n_kg_ha": (80, "low_nitrogen"),
    "p_kg_ha": (15, "low_phosphorus"),
    "k_kg_ha": (100, "low_potassium"),
}
ACID_PH = 5.0
SOIL_TEST_EVERY = timedelta(days=365)
SEVERITY_RANK = {"urgent": 0, "act": 1, "watch": 2}


def _rec(problem: str, target: str, severity: str, evidence: str, fill: dict) -> dict:
    kb = KB[problem]
    actions = []
    for a in kb["actions"]:
        order = None
        if a["order"] is not None:
            order = dict(a["order"])
            for k, v in fill.items():  # the block / hive / machine this is about
                if k not in order and (k != "block" or order["action"] not in ("service", "hive")):
                    order[k] = v
            if order["action"] == "service":
                order.pop("block", None)
        actions.append({"do": a["do"], "when": a["when"], "order": order})
    return {
        "id": f"{problem}:{target}",
        "problem": problem,
        "title": kb["problem"],
        "target": target,
        "severity": severity,
        "evidence": evidence,
        "signs": kb["signs"],
        "why": kb["why"],
        "actions": actions,
    }


def recommendations(db_url: str, day: date) -> list[dict]:
    now = datetime.combine(day, time(23, 59), tzinfo=IST)
    recs: list[dict] = []
    with psycopg.connect(db_url) as c:
        # --- what the scouts saw in the last two weeks
        obs = c.execute(
            "SELECT tag, seen, rust_class, bored_of_30 FROM plant_observations"
            " WHERE day > %s AND day <= %s"
            " AND source IN ('person', 'rover')",  # (close-up grades; the drone screens, M8)
            (day - SCOUT_WINDOW, day),
        ).fetchall()
        by_block: dict[str, dict] = defaultdict(
            lambda: {
                "graded": 0,
                "rusty": 0,
                "bored": [],
                "stem borer": 0,
                "quick wilt": 0,
                "fruit rot": 0,
            }
        )
        for tag, seen, rust_class, bored in obs:
            block, species = tag.split("-")[0], tag.split("-")[1]
            b = by_block[block]
            if species == "AR" and rust_class is not None:
                b["graded"] += 1
                b["rusty"] += rust_class >= 2
            if bored is not None:
                b["bored"].append(bored / 30)
            if seen in ("stem borer", "quick wilt", "fruit rot"):
                b[seen] += 1
        since = f"scouting {day - SCOUT_WINDOW + timedelta(days=1):%d %b}-{day:%d %b}"
        for block, b in sorted(by_block.items()):
            if b["graded"] >= 10:
                share = b["rusty"] / b["graded"]
                if share >= RUST_ACT:
                    sev = "urgent" if share >= RUST_URGENT else "act"
                    recs.append(
                        _rec(
                            "leaf_rust",
                            block,
                            sev,
                            f"{b['rusty']} of {b['graded']} Arabica bushes graded moderate or "
                            f"severe rust ({share:.0%}), {since}",
                            {"block": block},
                        )
                    )
            if len(b["bored"]) >= 5:
                bored = sum(b["bored"]) / len(b["bored"])
                if bored >= BORER_ACT:
                    sev = "urgent" if bored >= BORER_URGENT else "act"
                    recs.append(
                        _rec(
                            "berry_borer",
                            block,
                            sev,
                            f"{bored:.0%} of sampled berries bored ({len(b['bored'])} "
                            f"samples of 30), {since}",
                            {"block": block},
                        )
                    )
            if b["stem borer"]:
                recs.append(
                    _rec(
                        "stem_borer",
                        block,
                        "urgent",
                        f"{b['stem borer']} bushes with stem borer found, {since}",
                        {"block": block},
                    )
                )
            if b["quick wilt"]:
                recs.append(
                    _rec(
                        "quick_wilt",
                        block,
                        "urgent",
                        f"{b['quick wilt']} pepper vines wilting, {since}",
                        {"block": block},
                    )
                )
            if b["fruit rot"] >= 3:
                recs.append(
                    _rec(
                        "koleroga",
                        block,
                        "act",
                        f"{b['fruit rot']} areca palms with fruit rot, {since}",
                        {"block": block},
                    )
                )

        # --- the field stations' soil moisture (latest reading that has arrived)
        rows = c.execute(
            "SELECT DISTINCT ON (s.code) s.code, r.value, r.measured_at FROM sensor_readings r"
            " JOIN sensors s ON s.id = r.sensor_id WHERE s.code LIKE 'FS-%%-soil_moisture'"
            " AND r.quality = 'ok' AND r.measured_at <= %s AND r.received_at <= %s"
            " AND r.measured_at > %s ORDER BY s.code, r.measured_at DESC",
            (now, now, now - timedelta(days=2)),
        ).fetchall()
        for code, value, at in rows:
            block = code.split("-")[1]
            if value < DRY_ACT:
                sev = "urgent" if value < DRY_URGENT else "act"
                recs.append(
                    _rec(
                        "drought_stress",
                        block,
                        sev,
                        f"soil moisture {value:.3f} m3/m3 at {code} "
                        f"({at.astimezone(IST):%d %b %H:%M})",
                        {"block": block},
                    )
                )

        # --- the lab's soil tests
        tests = c.execute(
            "SELECT DISTINCT ON (b.code) b.code, t.tested_on, t.n_kg_ha, t.p_kg_ha, t.k_kg_ha, t.ph"
            " FROM soil_tests t JOIN blocks b ON b.id = t.block_id WHERE t.tested_on <= %s"
            " ORDER BY b.code, t.tested_on DESC",
            (day,),
        ).fetchall()
        tested = {}
        for code, on, n, p, k, ph in tests:
            tested[code] = on
            values = {"n_kg_ha": n, "p_kg_ha": p, "k_kg_ha": k}
            for key, (limit, problem) in SUFFICIENT.items():
                if values[key] < limit:
                    recs.append(
                        _rec(
                            problem,
                            code,
                            "act",
                            f"soil test {on:%d %b %Y}: {values[key]:.0f} kg/ha "
                            f"(sufficient from {limit})",
                            {"block": code},
                        )
                    )
            if ph < ACID_PH:
                recs.append(
                    _rec(
                        "acid_soil",
                        code,
                        "act",
                        f"soil test {on:%d %b %Y}: pH {ph:.2f}",
                        {"block": code},
                    )
                )
        overdue = [b.code for b in BLOCKS if day - tested.get(b.code, date.min) > SOIL_TEST_EVERY]
        if overdue:
            recs.append(
                _rec(
                    "soil_test_due",
                    "estate",
                    "watch",
                    f"no soil test in the last 12 months for {', '.join(overdue)}",
                    {"block": "all"},
                )
            )

        # --- the maintenance log and the beekeeper's records (latest status, last 3 days)
        status = c.execute(
            "SELECT DISTINCT ON (entity) entity, status, detail FROM entity_state"
            " WHERE (entity LIKE 'asset:%%' OR entity LIKE 'hive:%%') AND time <= %s AND time > %s"
            " ORDER BY entity, time DESC",
            (now, now - timedelta(days=3)),
        ).fetchall()
        for entity, st, detail in status:
            kind, code = entity.split(":", 1)
            if kind == "asset" and st == "faulty":
                recs.append(
                    _rec(
                        "machine_down",
                        code,
                        "act",
                        f"{code} is broken down (maintenance log)",
                        {"asset": code},
                    )
                )
            if kind == "hive" and st in ("weak", "low stores"):
                recs.append(
                    _rec(
                        "weak_colony",
                        code,
                        "watch",
                        f"{code}: {st} ({detail.get('strength_frames', '?')} frames, "
                        f"{detail.get('stores_kg', '?')} kg stores)",
                        {"hive": code},
                    )
                )
    recs.sort(key=lambda r: (SEVERITY_RANK[r["severity"]], r["problem"], r["target"]))
    return recs
