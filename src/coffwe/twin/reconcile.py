"""Reconciliation: what the twin inferred happened, checked against what was asked for and
what was written down -- and every order checked against the data. (Twin side.)

Each estate day, after the estimators have run:

  inferred -> records   water gains in a block (from the soil probes): your irrigation
                        order? the dry-season irrigation policy? did the reservoir fall
                        (the pumps drew water)? -- 'matched', 'unrecorded' (irrigated, but
                        nobody ordered or logged it) or 'unexplained' (water arrived that
                        the rain gauge missed -- a clogged gauge?)
                        milk drops: is an illness recorded for her? -- 'matched' or
                        'unrecorded' (check the cow)
  orders -> data        each order due that day: irrigate -> did water arrive? spray /
                        fertilize -> did the stores record the product used on that block?
                        pick -> is there a picking register entry? soil test -> a lab
                        result? service -> a repair in the maintenance log? -- 'matched',
                        'not done', or 'unverifiable' (heavy rain hides irrigation)

The twin reads what you *asked for* in the control log (action, block, when, whether you
cancelled it) -- never the simulator's own report of what it did.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import psycopg
from psycopg.types.json import Jsonb

IST = ZoneInfo("Asia/Kolkata")
RESERVOIR_DRAW_M = 0.02  # a morning fall of the reservoir beyond seepage: the pumps ran
HEAVY_RAIN_MM = 10.0  # this much rain hides an irrigation in the soil probes
ILLNESS_WINDOW = (timedelta(days=3), timedelta(days=1))  # recorded up to 3 days before/1 after
PRODUCT_ITEMS = {  # a spray order's product -> the stores item it uses
    "bordeaux": ("CU-SULPHATE", "LIME"),
    "beauveria": ("BEAUVERIA",),
}


def _t(day: date, hh: int = 0) -> datetime:
    return datetime.combine(day, time(hh), tzinfo=IST)


def reconcile_day(c: psycopg.Connection, day: date) -> dict[str, int]:
    out = {"matched": 0, "unrecorded": 0, "unexplained": 0, "not done": 0, "unverifiable": 0}
    orders = _orders(c, day)
    policy = _policy(c, day)
    rain = _rain(c, day)
    drew = _reservoir_draw(c, day)

    # --- inferred water gains
    for eid, entity, amount in c.execute(
        "SELECT id, entity, amount FROM twin_events WHERE kind = 'water gain'"
        " AND status = 'open' AND time >= %s AND time < %s",
        (_t(day), _t(day + timedelta(days=1))),
    ).fetchall():
        block = entity.split(":")[1]
        order = next((o for o in orders if o["action"] == "irrigate" and o["block"] == block), None)
        if order:
            status, why = "matched", {"order": order["id"], "note": "your irrigation order"}
        elif policy.get("dry_irrigation"):
            status, why = "matched", {"policy": "dry-season irrigation"}
        elif drew is not None and drew > RESERVOIR_DRAW_M:
            status = "unrecorded"
            why = {
                "note": f"irrigated (the reservoir fell {drew * 100:.0f} cm this morning), "
                "but no order, policy or record says so"
            }
        else:
            status = "unexplained"
            why = {
                "note": f"{amount:.0f} mm arrived that the rain gauge ({rain:.1f} mm) didn't"
                " see, and the reservoir didn't fall -- a clogged gauge? a leak?"
            }
        _settle(c, eid, status, why)
        out[status] += 1

    # --- inferred milk drops
    for eid, entity, at in c.execute(
        "SELECT id, entity, time FROM twin_events WHERE kind = 'milk drop' AND status = 'open'"
        " AND time < %s",
        (_t(day + timedelta(days=1)),),
    ).fetchall():
        cow, on = entity.split(":")[1], at.astimezone(IST).date()
        if day < on + ILLNESS_WINDOW[1]:
            continue  # give the keeper a day to write it up
        ill = c.execute(
            "SELECT h.subject, h.occurred_on FROM cattle_health_events h JOIN cattle k"
            " ON k.id = h.cattle_id WHERE k.code = %s AND h.event_type = 'illness'"
            " AND h.occurred_on BETWEEN %s AND %s ORDER BY h.occurred_on LIMIT 1",
            (cow, on - ILLNESS_WINDOW[0], on + ILLNESS_WINDOW[1]),
        ).fetchone()
        if ill:
            status, why = "matched", {"note": f"{ill[0]} (recorded {ill[1]:%d %b})"}
        else:
            status, why = (
                "unrecorded",
                {"note": "her milk fell, but no illness is recorded: check her"},
            )
        _settle(c, eid, status, why)
        out[status] += 1

    # --- every order due today, checked against the data
    for o in orders:
        status, why = _check_order(c, day, o, rain)
        if status is None:
            continue
        entity = (
            f"block:{o['block']}"
            if o.get("block")
            else f"hive:{o['hive']}"
            if o.get("hive")
            else f"asset:{o.get('asset', '?')}"
        )
        c.execute(
            "INSERT INTO twin_events (time, entity, kind, amount, unit, status, detail)"
            " VALUES (%s, %s, 'order check', NULL, NULL, %s, %s)",
            (_t(day, 12), entity, status, Jsonb({"order": o["id"], "action": o["action"]} | why)),
        )
        out[status] += 1
    return out


def _settle(c: psycopg.Connection, eid: int, status: str, why: dict) -> None:
    c.execute(
        "UPDATE twin_events SET status = %s, detail = detail || %s WHERE id = %s",
        (status, Jsonb(why), eid),
    )


def _orders(c: psycopg.Connection, day: date) -> list[dict]:
    """Your orders due today (as asked: never the simulator's report of doing them)."""
    rows = c.execute(
        "SELECT control_id, params FROM control_log WHERE kind = 'order'"
        " AND status <> 'cancelled' AND start_at >= %s AND start_at < %s",
        (_t(day), _t(day + timedelta(days=1))),
    ).fetchall()
    out = []
    for cid, p in rows:
        blocks = [p["block"]] if p.get("block") not in (None, "all") else [None]
        if p.get("block") == "all":
            from coffwe.estate_data import BLOCKS

            blocks = [b.code for b in BLOCKS]
        out += [p | {"id": cid, "block": b} for b in blocks]
    return out


def _policy(c: psycopg.Connection, day: date) -> dict:
    from coffwe.sim.policy import DEFAULTS

    pol = dict(DEFAULTS)
    for (params,) in c.execute(
        "SELECT params FROM control_log WHERE kind = 'policy' AND status <> 'cancelled'"
        " AND start_at <= %s AND (end_at IS NULL OR end_at > %s) ORDER BY control_id",
        (_t(day), _t(day)),
    ):
        pol.update(params)
    return pol


def _rain(c: psycopg.Connection, day: date) -> float:
    total, n = c.execute(
        "SELECT coalesce(sum(r.value), 0), count(*) FROM sensor_readings r JOIN sensors s"
        " ON s.id = r.sensor_id WHERE s.code = 'WX-CORE-rainfall' AND r.quality = 'ok'"
        " AND r.measured_at >= %s AND r.measured_at < %s",
        (_t(day), _t(day + timedelta(days=1))),
    ).fetchone()
    return float(total) * 96 / n if n else 0.0


def _reservoir_draw(c: psycopg.Connection, day: date) -> float | None:
    """How far the reservoir fell between dawn and midday (irrigation runs 06-12)."""

    def level(t0, t1):
        return c.execute(
            "SELECT avg(r.value) FROM sensor_readings r JOIN sensors s ON s.id = r.sensor_id"
            " WHERE s.code = 'RES-01-water_level' AND r.quality = 'ok'"
            " AND r.measured_at >= %s AND r.measured_at < %s",
            (t0, t1),
        ).fetchone()[0]

    a, b = level(_t(day, 4), _t(day, 6)), level(_t(day, 12), _t(day, 14))
    return None if a is None or b is None else float(a - b)


def _check_order(c, day, o, rain) -> tuple[str | None, dict]:
    action, block = o["action"], o.get("block")
    if action == "irrigate":
        if rain >= HEAVY_RAIN_MM:
            return "unverifiable", {"note": f"{rain:.0f} mm of rain: the probes can't tell"}
        seen = c.execute(
            "SELECT amount FROM twin_events WHERE kind = 'water gain' AND entity = %s"
            " AND time >= %s AND time < %s",
            (f"block:{block}", _t(day), _t(day + timedelta(days=1))),
        ).fetchone()
        if seen:
            return "matched", {"note": f"the probes saw ~{seen[0]:.0f} mm arrive"}
        return "not done", {"note": "no water reached the probes: pump or valve fault?"}
    if action in ("spray", "fertilize"):
        product = o.get("product", "")
        items = PRODUCT_ITEMS.get(product, (product,))
        used = c.execute(
            "SELECT count(*) FROM inventory_movements m JOIN inventory_items i ON i.id = m.item_id"
            " JOIN blocks b ON b.id = m.block_id WHERE b.code = %s AND m.reason = 'used'"
            " AND i.code = ANY(%s) AND m.occurred_at >= %s AND m.occurred_at < %s",
            (block, list(items), _t(day), _t(day + timedelta(days=2))),
        ).fetchone()[0]
        if used:
            return "matched", {"note": f"the stores record {product} used on {block}"}
        return "not done", {"note": f"no {product} drawn from the stores for {block}"}
    if action == "pick":
        kg = c.execute(
            "SELECT sum(r.picked_kg) FROM picking_register r JOIN blocks b ON b.id = r.block_id"
            " WHERE b.code = %s AND r.picked_on BETWEEN %s AND %s",
            (block, day, day + timedelta(days=1)),
        ).fetchone()[0]
        if kg:
            return "matched", {"note": f"{float(kg):.0f} kg picked in {block}"}
        return "not done", {"note": f"no picking registered in {block}"}
    if action == "hive" and o.get("do") == "feed":
        fed = c.execute(
            "SELECT sum(x.sugar_kg) FROM hive_feedings x JOIN hives h ON h.id = x.hive_id"
            " WHERE h.code = %s AND x.fed_on BETWEEN %s AND %s",
            (o.get("hive"), day, day + timedelta(days=1)),
        ).fetchone()[0]
        if fed:
            return "matched", {"note": f"{float(fed):g} kg of sugar in the feeding log"}
        return "not done", {"note": "no feeding in the beekeeper's log"}
    if action == "soil_test":
        n = c.execute(
            "SELECT count(*) FROM soil_tests t JOIN blocks b ON b.id = t.block_id"
            " WHERE b.code = %s AND t.tested_on BETWEEN %s AND %s",
            (block, day, day + timedelta(days=1)),
        ).fetchone()[0]
        return (
            ("matched", {"note": "lab result in"}) if n else ("not done", {"note": "no lab result"})
        )
    if action == "service":
        n = c.execute(
            "SELECT count(*) FROM asset_events e JOIN assets a ON a.id = e.asset_id"
            " WHERE a.code = %s AND e.event_type IN ('repair', 'maintenance')"
            " AND e.occurred_on BETWEEN %s AND %s",
            (o.get("asset"), day, day + timedelta(days=2)),
        ).fetchone()[0]
        return (
            ("matched", {"note": "in the maintenance log"})
            if n
            else ("not done", {"note": "no repair or service in the maintenance log"})
        )
    return None, {}
