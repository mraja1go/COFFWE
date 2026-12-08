"""The stores: what's on the shelves, what's coming in from the fields, and what will be
needed (twin side, Phase 4 M5c).

Inputs (fertilizer, sprays, feed, fuel, bags, spares, saplings) -- from the stores ledger
  on hand        the sum of every movement (the ledger is append-only)
  rate of use    the last four weeks' "used" movements
  alerts         below its reorder level; runs out in N days at the current rate; the
                 **next requirement**: fertilizer-calendar applications in the next 60 days
                 (kg/ha x the blocks' hectares) against what's on hand, with a buy-by date;
                 jute bags for the rest of the harvest (the twin's own crop estimate x
                 outturn / 60 kg a bag)

Produce (coffee batches; pepper, areca and honey lots) -- by stage and where it is
  alerts         coffee waiting at the pulper too long (a breakdown?); lots drying much
                 longer than they should (rain on the yard? move them under cover)
"""

from collections import defaultdict
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import psycopg

from coffwe.estate_data import BLOCKS
from coffwe.sim.nutrients import ACRE_HA, DEFAULT_CALENDAR, PRODUCTS
from coffwe.twin.alerts import AlertBook

IST = ZoneInfo("Asia/Kolkata")
HORIZON = timedelta(days=60)
LEAD_TIME = timedelta(days=10)  # order this long before it's needed
RATE_WINDOW = timedelta(days=28)
RUNS_OUT_WATCH, RUNS_OUT_ACT = 21, 7  # days of cover left
CALENDAR_FIRST_YEAR = 2026
OUTTURN = {"AR": 0.20, "RB": 0.42}  # dried coffee per kg of cherry (washed / natural)
BAG_KG = 60.0
SLOW = {  # stage -> days after which it's too long
    ("coffee", "received"): 3,
    ("coffee", "drying"): 25,
    ("pepper", "drying"): 15,
    ("areca", "drying"): 90,
}
CULTIVATED_HA = sum(float(b.area_acres - b.buffer_acres) * ACRE_HA for b in BLOCKS)


def _calendar(c: psycopg.Connection, day: date) -> list[dict]:
    """The fertilizer calendar in force: your latest one, or the default."""
    t = datetime.combine(day, time(0), tzinfo=IST)
    row = c.execute(
        "SELECT params FROM control_log WHERE kind = 'fertilizer_plan' AND status <> 'cancelled'"
        " AND start_at <= %s AND (end_at IS NULL OR end_at > %s) ORDER BY control_id DESC LIMIT 1",
        (t, t),
    ).fetchone()
    return row[0]["entries"] if row else DEFAULT_CALENDAR


def requirements(c: psycopg.Connection, day: date) -> dict[str, list[tuple[date, float, str]]]:
    """Product -> [(date, kg, why)] the calendar applies in the next HORIZON days."""
    from coffwe.sim.nutrients import due_entries

    cal = _calendar(c, day)
    out: dict[str, list] = defaultdict(list)
    d = day + timedelta(days=1)
    while d <= day + HORIZON:
        for e in due_entries(cal, d, CALENDAR_FIRST_YEAR):
            out[e["product"]].append((d, e["kg_per_ha"] * CULTIVATED_HA, e.get("why", "")))
        d += timedelta(days=1)
    return out


def stock(c: psycopg.Connection, day: date) -> list[dict]:
    """Every input: on hand, reorder level, recent use per day, days of cover."""
    end = datetime.combine(day + timedelta(days=1), time(0), tzinfo=IST)
    rows = c.execute(
        "SELECT i.code, i.name, i.category, i.unit, i.reorder_level,"
        " coalesce(sum(m.quantity) FILTER (WHERE m.occurred_at < %s), 0),"
        " coalesce(-sum(m.quantity) FILTER (WHERE m.reason = 'used' AND m.occurred_at >= %s"
        "   AND m.occurred_at < %s), 0)"
        " FROM inventory_items i LEFT JOIN inventory_movements m ON m.item_id = i.id"
        " GROUP BY 1, 2, 3, 4, 5 ORDER BY 3, 1",
        (end, end - RATE_WINDOW, end),
    ).fetchall()
    out = []
    for code, name, cat, unit, reorder, on_hand, used in rows:
        rate = float(used) / RATE_WINDOW.days
        out.append(
            {
                "code": code,
                "name": name,
                "category": cat,
                "unit": unit,
                "on_hand": round(float(on_hand), 1),
                "reorder_level": float(reorder) if reorder is not None else None,
                "use_per_day": round(rate, 2),
                "days_of_cover": round(float(on_hand) / rate, 1) if rate > 0 else None,
            }
        )
    return out


def produce(c: psycopg.Connection, day: date) -> list[dict]:
    """Coffee batches and pepper/areca/honey lots, as the estate's records have them."""
    lots = []
    for code, kind, block, harvested, kg, out_kg, status, since in c.execute(
        "SELECT h.code, s.code, b.code, h.harvested_on, h.cherry_kg, h.output_kg, h.status,"
        " h.harvested_on FROM harvest_batches h JOIN species s ON s.id = h.species_id"
        " JOIN blocks b ON b.id = h.block_id WHERE h.harvested_on <= %s"
        " AND h.status <> 'dispatched'",
        (day,),
    ):
        lots.append(
            {
                "code": code,
                "product": "coffee",
                "variety": kind,
                "source": block,
                "harvested_on": harvested,
                "fresh_kg": float(kg),
                "dry_kg": float(out_kg) if out_kg else None,
                "stage": status,
                "stage_since": since,
            }
        )
    for code, product, source, harvested, fresh, dry, stage, since, site in c.execute(
        "SELECT code, product, source, harvested_on, fresh_kg, dry_kg, stage, stage_since, site"
        " FROM produce_lots WHERE harvested_on <= %s AND stage <> 'dispatched'",
        (day,),
    ):
        lots.append(
            {
                "code": code,
                "product": product,
                "source": source,
                "harvested_on": harvested,
                "fresh_kg": fresh,
                "dry_kg": dry,
                "stage": stage,
                "stage_since": since or harvested,
                "site": site,
            }
        )
    return lots


class InventoryAlerts(AlertBook):
    def daily(self, c: psycopg.Connection, day: date, crop=None) -> None:
        now = datetime.combine(day + timedelta(days=1), time(0), tzinfo=IST)
        raised = set()
        items = {s["code"]: s for s in stock(c, day)}
        for s in items.values():
            key = (f"item:{s['code']}", "low stock")
            if s["reorder_level"] is not None and s["on_hand"] < s["reorder_level"]:
                raised.add(key)
                self.raise_(
                    key,
                    "inventory",
                    "act",
                    f"{s['name']}: below reorder level",
                    f"{s['on_hand']:g} {s['unit']} on hand; reorder at {s['reorder_level']:g}",
                    now,
                    item=s["code"],
                )
            cover = s["days_of_cover"]
            if cover is not None and cover < RUNS_OUT_WATCH:
                key = (f"item:{s['code']}", "runs out")
                raised.add(key)
                self.raise_(
                    key,
                    "inventory",
                    "act" if cover < RUNS_OUT_ACT else "watch",
                    f"{s['name']}: runs out in ~{cover:.0f} days",
                    f"{s['on_hand']:g} {s['unit']} at ~{s['use_per_day']:g} a day "
                    "(the last four weeks)",
                    now,
                    item=s["code"],
                )
        # the fertilizer calendar's next applications
        for product, needs in requirements(c, day).items():
            have = items.get(product, {}).get("on_hand", 0.0)
            total = sum(kg for _, kg, _ in needs)
            first = needs[0][0]
            if total > have:
                key = (f"item:{product}", "next requirement")
                raised.add(key)
                name = PRODUCTS.get(product, {}).get("name", product)
                buy_by = first - LEAD_TIME
                buy = f"buy {total - have:,.0f} kg " + (
                    "now" if buy_by <= day else f"by {buy_by:%d %b}"
                )
                self.raise_(
                    key,
                    "inventory",
                    "act" if buy_by <= day + timedelta(days=7) else "watch",
                    f"{name}: {total:,.0f} kg needed by {first:%d %b}",
                    f"the fertilizer calendar applies {total:,.0f} kg in the next "
                    f"{HORIZON.days} days ({needs[0][2]}); {have:,.0f} kg on hand -- {buy}",
                    now,
                    item=product,
                    needed_on=first.isoformat(),
                    short_kg=round(total - have),
                )
        # jute bags for the rest of the coffee harvest
        if crop is not None and day.month in (10, 11, 12, 1, 2, 3):
            left = crop.estimate(day)
            dried = sum(
                e["season_left_kg"][0] * OUTTURN[code.split("-")[1]] for code, e in left.items()
            )
            bags = dried / BAG_KG
            have = items.get("JUTE-BAG", {}).get("on_hand", 0.0)
            key = ("item:JUTE-BAG", "next requirement")
            if bags > have:
                raised.add(key)
                self.raise_(
                    key,
                    "inventory",
                    "watch",
                    "Jute bags: short for the rest of the harvest",
                    f"~{dried:,.0f} kg of dried coffee still to come (the twin's crop "
                    f"estimate) needs ~{bags:,.0f} bags; {have:,.0f} on hand",
                    now,
                    item="JUTE-BAG",
                )
        # produce stuck in a stage
        for lot in produce(c, day):
            limit = SLOW.get((lot["product"], lot["stage"]))
            since = lot["stage_since"]
            if limit and since and (day - since).days > limit:
                key = (f"lot:{lot['code']}", "slow")
                raised.add(key)
                what = (
                    "waiting to be pulped"
                    if lot["stage"] == "received"
                    else f"still drying after {(day - since).days} days"
                )
                hint = (
                    "is the pulper working?"
                    if lot["stage"] == "received"
                    else "rain on the yard? move it under the polyhouse"
                )
                self.raise_(
                    key,
                    "produce",
                    "watch",
                    f"{lot['code']} ({lot['product']}): {what}",
                    f"{lot['fresh_kg']:,.0f} kg from {lot['source']}, since "
                    f"{since:%d %b} -- {hint}",
                    now,
                )
        self.keep_only("inventory", {k for k in raised if k[0].startswith("item:")}, now)
        self.keep_only("produce", {k for k in raised if k[0].startswith("lot:")}, now)
