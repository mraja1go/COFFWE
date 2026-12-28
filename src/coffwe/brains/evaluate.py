# ruff: noqa: E501  (report text and SQL read better unbroken)
"""Phase 5 M4: the paired evaluation -- the brains against the estate's own manager.

Two fresh estates from the same seed (the same weather and chance events) ran side by side
through the whole system: in one the baseline manager decided everything (partly from the
simulator's truth); in the other all four brains acted, from what the estate knows. Graded
from each estate's records and answer key over the same days:

  harvest     cherry picked, the share of what ripened that was picked, ripe cherry left
              hanging at the end, the berry borer and leaf rust (true levels)
  water       pump hours and irrigation block-days (from the machines' own counters, whoever
              ordered it), block-days the coffee was water-stressed (the true soil water)
  pests       sprays and gleaning (the spray log), copper and biocontrol used (the stores)
  bees        honey harvested, sugar fed, colonies lost, hive-days nearly out of stores (truth)
  machines    breakdowns, machine-days out of action (truth)
  labour      picker-days
  money       a rough margin at the what-if's price list (coffee, honey, wages, sprays, sugar)
  the brains  what they sent, what they asked you, what the estate refused

    uv run python -m coffwe.brains evaluate   -> docs/phase5-evaluation.md, data/validate/p5-results.json
"""

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import psycopg

from coffwe.validate import run as R

DOC = Path("docs/phase5-evaluation.md")
RESULTS = R.VAL / "p5-results.json"
SUGAR_RS_KG = 45.0  # (not on the what-if price list)
STRESS_AVAILABLE = 0.22  # available water under this = stress past the default threshold (0.6)


SEED: int | None = None  # (another seed's paired runs: own databases, folders, scorecard)


def _url(arm: str) -> str:
    R.configure(arm, SEED)
    return R._psql_url(R.db_url())


def _clock_note() -> str:
    """How the runs kept time (the stepped clock, or the wall clock at a speed)."""
    notes = []
    for arm in R.ARMS:
        R.configure(arm, SEED)
        m = json.loads((R.RUN / "manifest.json").read_text())
        if m.get("clock") == "stepped":
            stalls = max((x.get("stalls") or 0) for x in m["samples"]) if m["samples"] else 0
            notes.append(f"{arm}: stepped clock, {stalls} stall{'s' if stalls != 1 else ''}")
        else:
            notes.append(f"{arm}: wall clock at {m.get('speed') or 900:g}×")
    return "; ".join(notes)


def window() -> tuple[date, date]:
    """The days both arms covered after the brains took over (the day after the start)."""
    ms = []
    for a in R.ARMS:
        R.configure(a, SEED)
        ms.append(json.loads((R.RUN / "manifest.json").read_text()))
    for arm, m in zip(R.ARMS, ms, strict=True):
        if m.get("aborted"):
            raise SystemExit(f"the {arm} run was stopped: {m['aborted']} -- run it again")
        worst = max((x.get("behind_hours") or x.get("behind_h") or 0) for x in m["samples"])
        if worst > R.MAX_BEHIND_H:
            raise SystemExit(
                f"the {arm} run fell {worst:.0f} estate hours behind its clock -- run it again"
            )
    on = [datetime.fromisoformat(m["brains_on"]).date() for m in ms if m.get("brains_on")]
    first = [datetime.fromisoformat(m["start"]).date() for m in ms]
    start = max(first + on) + timedelta(days=1)  # (after the twin's warm-up)
    end = min(
        (
            datetime.fromisoformat(m["end"])
            if m.get("end")
            else datetime.fromisoformat(m["start"]) + timedelta(days=m["samples"][-1]["estate_day"])
        ).date()
        for m in ms
    ) - timedelta(days=1)
    return start, end


def _soil_bounds() -> dict[str, tuple[float, float]]:
    """Each block's wilting point and field capacity (m3/m3), from the soil model."""
    from coffwe.estate_data import BLOCKS
    from coffwe.sim.soil import SoilModel

    m = SoilModel(BLOCKS)
    return {
        b.code: (float(m.s_wp[i] / m.depth_mm[i]), float(m.s_fc[i] / m.depth_mm[i]))
        for i, b in enumerate(BLOCKS)
    }


def measure(arm: str, d0: date, d1: date) -> dict:
    from coffwe.whatif.engine import OUTTURN, PRICES

    price = {k: v[2] for k, v in PRICES.items()}
    with psycopg.connect(_url(arm)) as c:

        def one(sql, *args):
            return c.execute(sql, args).fetchone()[0]

        def rows(sql, *args):
            return c.execute(sql, args).fetchall()

        picked = dict(
            rows(
                "SELECT r.variety, sum(r.picked_kg) FROM picking_register r WHERE r.picked_on BETWEEN %s AND %s GROUP BY 1",
                d0,
                d1,
            )
        )
        picked = {k.strip(): float(v) for k, v in picked.items()}
        ripened = float(
            one(
                "SELECT coalesce(sum(value), 0) FROM answer_key_daily WHERE attr = 'ripened_kg' AND day BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        left = float(
            one(
                "SELECT coalesce(sum(value), 0) FROM answer_key_daily WHERE attr = 'ripe_kg' AND day = %s",
                d1,
            )
        )
        ripe_before = float(  # (already ripe when the window opened: picked in it too)
            one(
                "SELECT coalesce(sum(value), 0) FROM answer_key_daily WHERE attr = 'ripe_kg' AND day = %s",
                d0 - timedelta(days=1),
            )
        )
        borer = rows(
            "SELECT avg(value), max(value) FROM answer_key_daily WHERE attr = 'cbb_infestation' AND day BETWEEN %s AND %s",
            d0,
            d1,
        )[0]
        rust = rows(
            "SELECT avg(value), max(value) FROM answer_key_daily WHERE attr = 'rust_incidence' AND entity LIKE '%%-AR' AND day BETWEEN %s AND %s",
            d0,
            d1,
        )[0]
        picker_days = int(
            one(
                "SELECT count(DISTINCT (p.worker_id, b.harvested_on)) FROM harvest_picks p JOIN harvest_batches b ON b.id = p.batch_id"
                " WHERE b.harvested_on BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        # the machines' own counters: pump hours, valve cycles (usage since service; a service resets it)
        usage: dict = {}
        for ent, _t, u in rows(
            "SELECT entity, time, (detail->>'usage_since_service')::float FROM entity_state WHERE (entity = 'asset:PUMP-01' OR entity LIKE 'asset:VALVE-%%')"
            " AND time::date BETWEEN %s AND %s ORDER BY entity, time",
            d0 - timedelta(days=1),
            d1,
        ):
            usage.setdefault(ent, []).append(u or 0.0)

        def used(series):
            return sum(
                max(0.0, b - a) if b >= a else b for a, b in zip(series, series[1:], strict=False)
            )

        pump_h = used(usage.get("asset:PUMP-01", []))
        irrigation_days = sum(used(v) for k, v in usage.items() if k.startswith("asset:VALVE-"))
        bounds = _soil_bounds()
        stress = 0
        for ent, sm in rows(
            "SELECT entity, value FROM answer_key_daily WHERE attr = 'soil_moisture' AND day BETWEEN %s AND %s",
            d0,
            d1,
        ):
            wp, fc = bounds[ent.split(":")[1]]
            stress += (float(sm) - wp) / (fc - wp) < STRESS_AVAILABLE
        sprays = dict(
            rows(
                "SELECT split_part(action, ' ', 1), count(*) FROM ipm_log WHERE done_on BETWEEN %s AND %s GROUP BY 1",
                d0,
                d1,
            )
        )
        inputs = dict(
            rows(
                "SELECT i.code, -sum(m.quantity) FROM inventory_movements m JOIN inventory_items i ON i.id = m.item_id WHERE m.reason = 'used'"
                " AND i.code IN ('CU-SULPHATE', 'LIME', 'BEAUVERIA') AND m.occurred_at::date BETWEEN %s AND %s GROUP BY 1",
                d0,
                d1,
            )
        )
        inputs = {k.strip(): float(v) for k, v in inputs.items()}
        honey = float(
            one(
                "SELECT coalesce(sum(honey_kg), 0) FROM honey_harvests WHERE harvested_on BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        sugar = float(
            one(
                "SELECT coalesce(sum(sugar_kg), 0) FROM hive_feedings WHERE fed_on BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        lost = dict(
            rows(
                "SELECT end_reason, count(*) FROM bee_colonies WHERE ended_on BETWEEN %s AND %s GROUP BY 1",
                d0,
                d1,
            )
        )
        hungry = int(
            one(
                "SELECT count(*) FROM answer_key_daily WHERE attr = 'stores_kg' AND value < 0.3 AND day BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        failures = int(
            one(
                "SELECT count(*) FROM asset_events WHERE event_type = 'failure' AND occurred_on BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        services = int(
            one(
                "SELECT count(*) FROM asset_events WHERE event_type = 'maintenance' AND occurred_on BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        down = float(
            one(
                "SELECT coalesce(sum(value), 0) FROM answer_key_daily WHERE attr = 'faulty' AND day BETWEEN %s AND %s",
                d0,
                d1,
            )
        )
        brains = dict(
            rows(
                "SELECT status, count(*) FROM brain_proposals WHERE start_at::date BETWEEN %s AND %s GROUP BY 1",
                d0,
                d1,
            )
        )
        by_brain = rows(
            "SELECT brain, status, count(*) FROM brain_proposals WHERE start_at::date BETWEEN %s AND %s GROUP BY 1, 2 ORDER BY 1, 2",
            d0,
            d1,
        )
    coffee_rs = (
        picked.get("AR", 0) * OUTTURN["AR"] * price["coffee_arabica"]
        + picked.get("RB", 0) * OUTTURN["RB"] * price["coffee_robusta"]
    )
    # each spray material at its own price (Phase 6: one "biocontrol average" for all three
    # charged Bordeaux's lime at ~20x its price, penalising whoever sprayed Bordeaux most)
    spray_rs = (
        inputs.get("CU-SULPHATE", 0) * price["copper_sulphate"]
        + inputs.get("LIME", 0) * price["lime"]
        + inputs.get("BEAUVERIA", 0) * price["beauveria"]
    )
    margin = (
        coffee_rs
        + honey * price["honey"]
        - picker_days * price["wage"]
        - spray_rs
        - sugar * SUGAR_RS_KG
    )
    return {
        "picked_kg": round(sum(picked.values())),
        "picked_ar_kg": round(picked.get("AR", 0)),
        "picked_rb_kg": round(picked.get("RB", 0)),
        "ripened_kg": round(ripened),
        "ripe_before_kg": round(ripe_before),
        "picked_share": round(sum(picked.values()) / (ripe_before + ripened), 3)
        if ripe_before + ripened
        else None,
        "ripe_left_kg": round(left),
        "borer_mean": round(float(borer[0] or 0), 4),
        "borer_peak": round(float(borer[1] or 0), 4),
        "rust_mean": round(float(rust[0] or 0), 4),
        "rust_peak": round(float(rust[1] or 0), 4),
        "picker_days": picker_days,
        "pump_hours": round(pump_h, 1),
        "irrigation_block_days": round(irrigation_days, 1),
        "stress_block_days": int(stress),
        "sprays": {k: int(v) for k, v in sprays.items()},
        "copper_sulphate_kg": round(inputs.get("CU-SULPHATE", 0), 1),
        "beauveria_kg": round(inputs.get("BEAUVERIA", 0), 1),
        "honey_kg": round(honey, 1),
        "sugar_kg": round(sugar, 1),
        "colonies_lost": {k: int(v) for k, v in lost.items()},
        "hive_days_near_empty": hungry,
        "breakdowns": failures,
        "services": services,
        "machine_days_down": round(down),
        "coffee_value_rs": round(coffee_rs),
        "margin_rs": round(margin),
        "brain_proposals": {k: int(v) for k, v in brains.items()},
        "by_brain": [[b, s, int(n)] for b, s, n in by_brain],
    }


ROWS = [  # (key, label, better: "up" / "down" / None)
    ("picked_kg", "Cherry picked (kg)", "up"),
    ("picked_ar_kg", "… Arabica (kg)", "up"),
    ("picked_rb_kg", "… Robusta (kg)", "up"),
    ("ripened_kg", "Cherry that ripened (kg, truth)", None),
    ("ripe_before_kg", "Ripe cherry on the bushes at the start (kg, truth)", None),
    ("picked_share", "Share of the ripe crop picked (ripe at the start + ripened)", "up"),
    ("ripe_left_kg", "Ripe cherry still hanging at the end (kg, truth)", "down"),
    ("borer_mean", "Berry borer, mean share of berries (truth)", "down"),
    ("borer_peak", "Berry borer, peak", "down"),
    ("rust_mean", "Leaf rust on Arabica, mean (truth)", "down"),
    ("rust_peak", "Leaf rust, peak", "down"),
    ("picker_days", "Picker-days", None),
    ("pump_hours", "Irrigation pump hours", None),
    ("irrigation_block_days", "Irrigation block-days (valve cycles)", None),
    ("stress_block_days", "Block-days water-stressed (truth)", "down"),
    ("copper_sulphate_kg", "Copper sulphate used (kg)", "down"),
    ("beauveria_kg", "Beauveria used (kg)", None),
    ("honey_kg", "Honey harvested (kg)", "up"),
    ("sugar_kg", "Sugar fed (kg)", None),
    ("hive_days_near_empty", "Hive-days under 0.3 kg of stores (truth)", "down"),
    ("breakdowns", "Machine breakdowns", "down"),
    ("services", "Machine services", None),
    ("machine_days_down", "Machine-days out of action (truth)", "down"),
    ("coffee_value_rs", "Coffee picked, value (₹, dried)", "up"),
    ("margin_rs", "Rough margin (₹: coffee + honey − wages − sprays − sugar)", "up"),
]


def write(seed: int | None = None) -> Path:
    global SEED, DOC, RESULTS
    SEED = seed
    if seed not in (None, 4242):
        DOC = Path(f"docs/phase5-evaluation-seed{seed}.md")
        RESULTS = R.VAL / f"p5-results-seed{seed}.json"
    d0, d1 = window()
    base, brains = measure("baseline", d0, d1), measure("brains", d0, d1)
    RESULTS.write_text(
        json.dumps(
            {"window": [str(d0), str(d1)], "baseline": base, "brains": brains},
            indent=1,
            default=str,
        )
    )
    L = [
        "# Phase 5 — the brains against the estate's own manager",
        "",
        f"*Generated by `uv run python -m coffwe.brains evaluate` (data: `data/validate/{RESULTS.name}`). "
        f"Two fresh estates, seed {seed or 4242}, side by side ({_clock_note()}); graded {d0} to {d1} ({(d1 - d0).days + 1} days).*",
        "",
        "In **baseline** the estate's own manager decides everything, partly from the simulator's truth (it sends "
        "pickers by the true ripe cherry and forces blossom irrigation by the true blossom state). In **brains** all "
        "four brains act, from what the estate knows, within their limits; what they would ask you about went "
        "unanswered (nobody approved anything), and the standing rules are the same in both.",
        "",
        "| Measure | Baseline | Brains | Brains − baseline |",
        "|---|---|---|---|",
    ]
    for key, label, better in ROWS:
        a, b = base.get(key), brains.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            diff = b - a
            mark = ""
            if better and abs(diff) > 0.005 * max(abs(a), abs(b), 1e-9):  # (under 0.5%: no change)
                mark = " ✅" if (diff > 0) == (better == "up") else " ❌"
            fmt = (
                (lambda x: f"{x:.1%}")
                if key == "picked_share"
                else (
                    lambda x: (
                        f"{x:.3f}"
                        if isinstance(x, float) and abs(x) < 1
                        else f"{x:,.0f}"
                        if abs(x) >= 100
                        else f"{x:g}"
                    )
                )
            )
            pct = (
                f" ({diff / a:+.0%})"
                if a and key not in ("picked_share",) and not key.startswith(("borer", "rust"))
                else ""
            )
            L.append(
                f"| {label} | {fmt(a)} | {fmt(b)} | {(('+' if diff > 0 else '') + fmt(diff)) if key != 'picked_share' else f'{diff * 100:+.1f} points'}{pct}{mark} |"
            )
    L += [
        "",
        f"**Sprays and gleaning:** baseline {base['sprays']}; brains {brains['sprays']}.",
        f"**Colonies lost:** baseline {base['colonies_lost'] or 'none'}; brains {brains['colonies_lost'] or 'none'}.",
        f"**The brains' proposals:** {brains['brain_proposals']}; by brain: {brains['by_brain']}.",
        "",
    ]
    DOC.write_text("\n".join(L).rstrip() + "\n")
    return DOC


if __name__ == "__main__":
    print(write())
