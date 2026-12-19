# ruff: noqa: E501  (long SQL strings and table descriptions read better unbroken)
"""The estate assistant's tools: everything it can look at, read-only, and orders it may only
*draft* (you confirm them in the app).

Every tool answers "as of" the estate clock (never the wall clock, never past "now"), and
says where each fact comes from:

  records   what the estate knows: registers, logs, books, sensors, scouting (people and
            machines), orders
  twin      what the twin believes: its estimates, alerts, forecasts and the ML models
  truth     the simulator's answer key -- what really is (only because this estate is
            simulated; a real estate couldn't know it)
"""

import json
import re
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import psycopg

IST = ZoneInfo("Asia/Kolkata")
MAX_ROWS = 200
TIMEOUT_MS = 8000

# --- the guide to the database (what the model reads to write its own SQL) ---------------------

TABLES = {
    # records
    "blocks": ("records", "the 10 coffee blocks B1..B10: area_acres, slope, soil, shade_pct"),
    "plants": (
        "records",
        "every plant: tag (e.g. B4-AR-00012: block-species-number), block_id, species_id",
    ),
    "species": (
        "records",
        "species codes: AR Arabica, RB Robusta, PP pepper, AN areca, others shade trees",
    ),
    "plant_events": (
        "records",
        "a plant's life: day, tag, event (died / uprooted / replanted), cause",
    ),
    "plant_observations": (
        "records",
        "scouting of one plant: day, tag, observer, source (person / drone / rover), seen (alive / dead / disease), rust_class 0-3, bored_of_30, confidence",
    ),
    "workers": ("records", "the 60 workers: code, full_name, role, employment_type"),
    "entity_state": (
        "records",
        "each day's status of every worker, cow, hive and machine: time, entity ('worker:W001', 'animal:C03', 'hive:HV-05', 'asset:PULPER-01'), status, health, detail json",
    ),
    "milkings": (
        "records",
        "the milk book: cattle_id, milked_on, session (morning/evening), litres, fat_pct",
    ),
    "cattle": ("records", "the herd: code, name, breed, sex, status"),
    "cattle_health_events": ("records", "vet book: occurred_on, event_type, subject, treatment"),
    "cattle_breeding_events": ("records", "heats, services, pregnancy checks, calvings"),
    "hives": ("records", "24 hives: code HV-01..HV-24"),
    "bee_colonies": (
        "records",
        "each colony in a hive: established_on, ended_on, end_reason (absconded / collapsed)",
    ),
    "hive_inspections": ("records", "weekly inspection: inspected_on, hive_id, frames, stores_kg"),
    "hive_feedings": ("records", "sugar syrup given: fed_on, hive_id, sugar_kg, reason"),
    "honey_harvests": ("records", "harvested_on, hive_id, honey_kg"),
    "weather_register": (
        "records",
        "daily weather at the mast: day, rain_mm, tmin_c, tmax_c, tmean_c",
    ),
    "regional_forecasts": (
        "records",
        "the district weather forecast: issued_on, target_day, lead_days, rain_mm, rain_chance, tmax_c",
    ),
    "sensors": ("records", "65 sensors: code (e.g. FS-B7-soil_moisture), measurement, unit"),
    "sensor_readings_daily": (
        "records",
        "daily rollup per sensor: bucket (day), sensor_id, avg/min/max/sum_value",
    ),
    "sensor_stations": ("records", "18 stations: code, status, last_seen_at"),
    "picking_register": ("records", "cherry picked: picked_on, block_id, variety, picked_kg"),
    "harvest_batches": (
        "records",
        "coffee lots: harvested_on, block_id, cherry_kg, processing_method, status, output_kg",
    ),
    "produce_lots": (
        "records",
        "pepper, areca and honey lots: product, harvested_on, fresh_kg, dry_kg, stage",
    ),
    "inventory_items": ("records", "stores items: code, name, category, unit, reorder_level"),
    "inventory_movements": (
        "records",
        "the stores ledger: item_id, quantity (+ in, - out), reason (purchase / used / produced), occurred_at",
    ),
    "assets": ("records", "41 machines: code, name, asset_type"),
    "asset_events": (
        "records",
        "machine log: occurred_on, event_type (failure / repair / maintenance), notes",
    ),
    "ipm_log": ("records", "sprays and pest work: done_on, block_id, action, scouted"),
    "trap_counts": ("records", "borer pheromone traps: counted_on, block_id, catch"),
    "blossom_records": ("records", "blossom diary: opened_on, block_id, variety, opened_pct"),
    "crop_counts": (
        "records",
        "October crop count: counted_on, block_id, variety, est_kg_per_bush",
    ),
    "soil_tests": ("records", "lab: tested_on, block_id, n/p/k_kg_ha, ph"),
    "control_log": (
        "records",
        "every order, policy, plan and nature control: kind, params json, start_at, status",
    ),
    "plant_detections": ("records", "raw drone/rover detections (before processing)"),
    # twin
    "twin_state": ("twin", "the twin's latest estimates: entity, attribute, value, sd, source"),
    "twin_alerts": (
        "twin",
        "alerts: raised_at, resolved_at, entity, kind, category, severity, title, evidence",
    ),
    "twin_forecasts": (
        "twin",
        "the ML models' forecasts: made_on, model, entity, target_day, value, lo, hi, detail",
    ),
    "twin_events": (
        "twin",
        "what the twin inferred happened (water gains, milk drops), and how it checked out",
    ),
    "twin_plants": (
        "twin",
        "the twin's belief per coffee bush: tag, rust_class (expected 0-3), p_rust2, borer, last_seen",
    ),
    # truth
    "answer_key_daily": (
        "truth",
        "the simulator's truth per day: day, entity ('estate', 'block:B4', 'crop:B4-AR', 'hive:HV-05', 'asset:X'), attr (rain_mm, tmax_c, soil_moisture, ripened_kg, rust_incidence, cbb_infestation, stores_kg, faulty), value",
    ),
    "plant_state": (
        "truth",
        "weekly truth per plant: time, tag, status, health, rust, defoliation, borer, cherry_kg",
    ),
}
GUIDE = "\n".join(f"- {t} [{src}]: {d}" for t, (src, d) in TABLES.items())

# How the tables join -- the facts a model can't guess (block_id is a number, "B2" lives in
# blocks.code, coffee is a species category...).
JOINS = """\
- Codes vs ids: every *_id column is an integer id, never a code. "B2" is blocks.code;
  join blocks b ON b.id = x.block_id and filter b.code = 'B2'. Same for species (s.id =
  plants.species_id), hives (h.id = hive_id), cattle (cattle.id = cattle_id), assets
  (a.id = asset_id), inventory_items (i.id = item_id), workers (w.id = ..._by_id).
- species.category is 'coffee' (codes AR Arabica, RB Robusta), 'intercrop' (PP pepper,
  AN areca) or 'shade' (the shade trees). "Coffee plants" = category 'coffee'.
- plants has one row per planted place (44,950); plants.status is always 'active' -- a
  place is dead or empty now if its latest plant_events row is 'died' or 'uprooted':
  SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= today ORDER BY tag, day DESC, id DESC
- Stock of a stores item now = sum(inventory_movements.quantity) for its item_id (+ in, - out).
- entity_state.entity is text like 'worker:W001', 'animal:C03', 'hive:HV-05', 'asset:PUMP-01',
  one row per entity per day (time = midnight IST).
- Dates: *_on and day columns are dates; occurred_at / time / raised_at are timestamps."""

_TYPES = {
    "integer": "int",
    "bigint": "int",
    "smallint": "int",
    "numeric": "num",
    "real": "num",
    "double precision": "num",
    "character varying": "text",
    "character": "text",
    "text": "text",
    "date": "date",
    "boolean": "bool",
    "jsonb": "json",
    "json": "json",
}


def table_guide(db_url: str) -> str:
    """The guide with every table's real columns (read from the database once)."""
    if db_url in _GUIDE_CACHE:
        return _GUIDE_CACHE[db_url]
    with psycopg.connect(db_url) as c:
        cols: dict[str, list[str]] = {}
        for t, col, typ in c.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns"
            " WHERE table_schema = 'public' AND table_name = ANY(%s) ORDER BY table_name, ordinal_position",
            (list(TABLES),),
        ):
            short = _TYPES.get(typ, "time" if typ.startswith("timestamp") else typ)
            cols.setdefault(t, []).append(f"{col} {short}")
    lines = [
        f"- {t} [{src}]: {d}\n    columns: {', '.join(cols.get(t, []))}"
        for t, (src, d) in TABLES.items()
    ]
    _GUIDE_CACHE[db_url] = "\n".join(lines)
    return _GUIDE_CACHE[db_url]


_GUIDE_CACHE: dict[str, str] = {}


def estate_now(c: psycopg.Connection) -> datetime:
    """The estate clock's "now" (IST) -- the database's own estate_now()."""
    return c.execute("SELECT estate_now()").fetchone()[0].astimezone(IST)


def _rows(cur) -> list[dict]:
    cols = [d.name for d in cur.description]
    out = []
    for r in cur.fetchall():
        out.append({k: _plain(v) for k, v in zip(cols, r, strict=True)})
    return out


def _plain(v):
    if isinstance(v, datetime):
        return v.astimezone(IST).isoformat(timespec="minutes")
    if isinstance(v, date):
        return v.isoformat()
    if isinstance(v, float):
        return round(v, 4)
    if hasattr(v, "is_finite"):  # Decimal
        return float(v)
    return v


class EstateTools:
    """The assistant's tools, bound to the database (and, when running inside the live
    service, to the live estate for its truth and for checking order drafts)."""

    def __init__(self, db_url: str, live=None) -> None:
        self.db_url, self.live = db_url, live
        self.drafts: dict[int, dict] = {}

    def _conn(self) -> psycopg.Connection:
        c = psycopg.connect(self.db_url)
        c.read_only = True
        c.execute(f"SET statement_timeout = {TIMEOUT_MS}")
        return c

    # --- the tool table (what the model sees) ----------------------------------------------

    def specs(self) -> list[dict]:
        def fn(name, desc, props=None, required=()):
            return {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": props or {},
                        "required": list(required),
                    },
                },
            }

        s = {"type": "string"}
        return [
            fn(
                "estate_overview",
                "Start here. Today's date and time on the estate, workers at work, milk today, last rain, open alerts, dead plants and gaps, machines down, scouting mode.",
            ),
            fn(
                "blocks_summary",
                "All 10 blocks side by side: rust and borer in scouting, the twin's rust belief, available soil water, dead plants and gaps, open alerts. Use for 'which block has the most ...'.",
            ),
            fn(
                "plant_inventory",
                "What grows where: plants by species and category (coffee / intercrop / shade), planted places, living now, dead or empty now, causes of death, area. For one block (B1..B10) or, with no block, the WHOLE ESTATE (with a per-block breakdown).",
                {
                    "block": {
                        "type": "string",
                        "description": "B1..B10, or leave out for the whole estate",
                    }
                },
            ),
            fn(
                "workers",
                "The workforce: how many workers, by role (picker, field_worker, supervisor...) and employment type, and who is at work today.",
            ),
            fn(
                "herd",
                "The cattle herd: every animal (code, name, breed, status) with its milk yesterday, over the last 7 days and the last 30 days; herd totals.",
            ),
            fn(
                "hives",
                "All 24 hives side by side: occupied or empty, latest inspection (frames, honey stores kg), sugar fed in the last 30 days, last harvest, last colony loss, open alerts; the lowest stores. Use for 'which hive ...'.",
            ),
            fn(
                "stores",
                "Stock in the stores now: fertilizers, biocontrols, saplings, feed, fuel, spares -- quantity in stock, reorder level, use in the last 30 days, last purchase.",
                {
                    "item": {
                        "type": "string",
                        "description": "optional word to filter, e.g. urea, vermicompost, fertilizer",
                    }
                },
            ),
            fn(
                "machines",
                "Machines: which are broken down now, and the recent log of failures, repairs and services (latest first).",
            ),
            fn(
                "query_sql",
                "Run one read-only SQL SELECT on the estate database (PostgreSQL). Use the table guide; dates are IST days; never past today. Returns up to 200 rows.",
                {"sql": s, "purpose": {"type": "string", "description": "what this query answers"}},
                ["sql"],
            ),
            fn(
                "describe_tables",
                "Column names and types of some tables, before writing SQL.",
                {"tables": {"type": "array", "items": s}},
                ["tables"],
            ),
            fn(
                "explain_block",
                "Everything that explains a block's state (e.g. why it is dry or sick): soil water now and the forecast, rain, irrigation, the probe, alerts, pests, scouting, dead plants.",
                {"block": {"type": "string", "description": "B1..B10"}},
                ["block"],
            ),
            fn(
                "explain_hive",
                "Everything about a hive: colonies and why they ended (absconded/collapsed), inspections, stores, feedings, harvests, alerts, forecasts.",
                {"hive": {"type": "string", "description": "HV-01..HV-24"}},
                ["hive"],
            ),
            fn(
                "plant_history",
                "One plant by tag: its life events (died, uprooted, replanted), scouting, the twin's belief and the truth.",
                {"tag": s},
                ["tag"],
            ),
            fn(
                "compare_periods",
                "Compare a measure between two periods (each a day or a date range). Measures: milk_l, rain_mm, picked_kg, honey_kg, workers_at_work, alerts_raised.",
                {"measure": s, "a_from": s, "a_to": s, "b_from": s, "b_to": s},
                ["measure", "a_from", "b_from"],
            ),
            fn(
                "twin_and_models",
                "The AI brains: the twin's estimate accuracy, sensor diagnosis, each ML model (what it predicts, its test skill, its live scoreboard), the per-plant twin, scouting machines.",
                {
                    "topic": {
                        "type": "string",
                        "description": "optional: twin, forecasts, models, scouting, diagnosis, whatif",
                    }
                },
            ),
            fn(
                "latest",
                "The latest of: forecasts (optionally a model and/or entity), alerts (open), twin estimates (entity prefix like 'block:B7' or 'hive:').",
                {
                    "what": {"type": "string", "description": "forecasts | alerts | twin"},
                    "model": s,
                    "entity": s,
                },
                ["what"],
            ),
            fn(
                "truth_now",
                "The simulator's truth right now for an entity (soil water, crop, a cow's milk, a hive's stores). Label it as truth.",
                {
                    "entity": {
                        "type": "string",
                        "description": "e.g. block:B7, crop:B7-AR, animal:C03, hive:HV-05",
                    }
                },
                ["entity"],
            ),
            fn(
                "draft_order",
                "Draft an order for the user to confirm (never sends it). action: irrigate {block, mm} | spray {block, product: bordeaux|beauveria} | pick {block, pickers} | fertilize {block, product, kg_per_ha} | hive {hive, do: harvest|feed|requeen} | service {asset} | replant {block} | soil_test {block}.",
                {
                    "action": s,
                    "params": {"type": "object"},
                    "on_day": {"type": "string", "description": "YYYY-MM-DD, default today"},
                    "reason": s,
                },
                ["action", "params", "reason"],
            ),
        ]

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return {"error": f"no tool {name!r}"}
        import inspect

        params = inspect.signature(fn).parameters
        args = dict(args or {})
        ignored = [k for k in args if k not in params]  # (small models invent arguments: drop them)
        for k in ignored:
            args.pop(k)
        try:
            out = fn(**args)
        except TypeError as e:
            return {
                "error": f"bad arguments for {name}: {e}. It takes: {', '.join(params) or 'nothing'}"
            }
        except psycopg.Error as e:
            err = {"error": f"database: {str(e).splitlines()[0]}"}
            if (
                name == "query_sql"
            ):  # (show the real columns of the tables it used: the usual mistake)
                used = [t for t in TABLES if re.search(rf"\b{t}\b", args.get("sql", ""), re.I)]
                err["real_columns"] = {
                    t: v["columns"]
                    for t, v in self.t_describe_tables(used).items()
                    if isinstance(v, dict)
                }
                err["hint"] = (
                    "*_id columns are integer ids: join the table that has the code (e.g. blocks b ON b.id = x.block_id WHERE b.code = 'B2')"
                )
            return err
        except ValueError as e:
            return {"error": str(e)}
        if ignored and isinstance(out, dict):
            out = {"note": f"ignored arguments {ignored}: {name} doesn't take them"} | out
        return out

    # --- tools ------------------------------------------------------------------------------

    def t_estate_overview(self) -> dict:
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            t1 = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=IST)
            last = c.execute(
                "SELECT max(time) FROM entity_state WHERE time < %s", (t1,)
            ).fetchone()[0]
            status = {}
            if last:
                for kind, st, n in c.execute(
                    "SELECT split_part(entity, ':', 1), status, count(*) FROM entity_state WHERE time = %s"
                    " GROUP BY 1, 2",
                    (last,),
                ):
                    status.setdefault(kind, {})[st] = n
            milk = dict(
                c.execute(
                    "SELECT milked_on, round(sum(litres)::numeric, 1)::float FROM milkings"
                    " WHERE milked_on BETWEEN %s AND %s GROUP BY 1",
                    (day - timedelta(days=1), day),
                ).fetchall()
            )
            rain = c.execute(
                "SELECT day, rain_mm FROM weather_register WHERE rain_mm >= 1 AND day <= %s"
                " ORDER BY day DESC LIMIT 1",
                (day,),
            ).fetchone()
            alerts = c.execute(
                "SELECT category, severity, count(*) FROM twin_alerts WHERE resolved_at IS NULL"
                " AND raised_at <= %s GROUP BY 1, 2 ORDER BY 1",
                (now,),
            ).fetchall()
            life = dict(
                c.execute(
                    "SELECT event, count(*) FROM plant_events WHERE day <= %s GROUP BY 1", (day,)
                ).fetchall()
            )
            gaps = c.execute(
                "SELECT count(*) FROM (SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= %s"
                " ORDER BY tag, day DESC, id DESC) e WHERE event IN ('died', 'uprooted')",
                (day,),
            ).fetchone()[0]
            mode = c.execute(
                "SELECT params->>'scouting_mode' FROM control_log WHERE kind = 'policy'"
                " AND params ? 'scouting_mode' AND status = 'active' ORDER BY control_id DESC LIMIT 1"
            ).fetchone()
        workers = status.get("worker", {})
        animals = status.get("animal", {})
        machines_down = status.get("asset", {}).get("faulty", 0)
        y = (day - timedelta(days=1)).isoformat()
        with self._conn() as c:
            fail = c.execute(
                "SELECT a.code, a.name, e.occurred_on, e.notes FROM asset_events e JOIN assets a ON a.id = e.asset_id"
                " WHERE e.event_type = 'failure' AND e.occurred_on <= %s ORDER BY e.occurred_on DESC, e.id DESC LIMIT 1",
                (day,),
            ).fetchone()
            by_block = dict(
                c.execute(
                    "SELECT split_part(tag, '-', 1), count(*) FROM (SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= %s"
                    " ORDER BY tag, day DESC, id DESC) e WHERE event IN ('died', 'uprooted') GROUP BY 1",
                    (day,),
                ).fetchall()
            )
        return {
            "source": "records + twin",
            "workers_at_work_today": workers.get("at work", 0),
            "workers_not_at_work_today": {k: v for k, v in workers.items() if k != "at work"},
            "workers_total": sum(workers.values()),
            "milk_today_litres_so_far": next(
                (v for k, v in milk.items() if k.isoformat() == day.isoformat()), 0
            ),
            f"milk_yesterday_litres ({y})": next(
                (v for k, v in milk.items() if k.isoformat() == y), None
            ),
            "cows_milking": animals.get("milking", 0),
            "machines_broken_down_now": machines_down,
            "last_machine_failure": {
                "machine": fail[0],
                "name": fail[1],
                "day": fail[2].isoformat(),
                "notes": fail[3],
            }
            if fail
            else None,
            "dead_plants_or_gaps_by_block_now": dict(
                sorted(
                    by_block.items(), key=lambda kv: int(kv[0][1:]) if kv[0][1:].isdigit() else 99
                )
            ),
            "now": now.isoformat(timespec="minutes"),
            "today": day.isoformat(),
            "weekday": day.strftime("%A"),
            "daily_status_as_of": _plain(last),
            "cows_by_status": status.get("animal", {}),
            "hives_by_status": status.get("hive", {}),
            "last_rain": {"day": rain[0].isoformat(), "mm": rain[1]} if rain else None,
            "open_alerts": [{"category": a, "severity": b, "n": n} for a, b, n in alerts],
            "plant_life_events_so_far": life,
            "plants_dead_or_gap_now_total": gaps,
            "scouting_mode": mode[0] if mode else "people",
        }

    _WRITE = re.compile(
        r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|call|do|vacuum|refresh|set|reset|lock|comment)\b",
        re.I,
    )

    def t_query_sql(self, sql: str, purpose: str = "") -> dict:
        q = sql.strip().rstrip(";").strip()
        if (
            not re.match(r"^(select|with)\b", q, re.I)
            or ";" in q
            or self._WRITE.search(_strip_strings(q))
        ):
            raise ValueError("only one read-only SELECT (or WITH ... SELECT) is allowed")
        with self._conn() as c:
            cur = c.execute(f"SELECT * FROM ({q}) q LIMIT {MAX_ROWS + 1}")
            rows = _rows(cur)
        more = len(rows) > MAX_ROWS
        return {
            "source": _sources(q),
            "rows": rows[:MAX_ROWS],
            "truncated": more,
            "n": min(len(rows), MAX_ROWS),
        }

    def t_describe_tables(self, tables: list[str]) -> dict:
        out = {}
        with self._conn() as c:
            for t in tables[:8]:
                cols = c.execute(
                    "SELECT column_name, data_type FROM information_schema.columns"
                    " WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
                    (t,),
                ).fetchall()
                out[t] = (
                    {
                        "source": TABLES.get(t, ("?", ""))[0],
                        "about": TABLES.get(t, ("", "?"))[1],
                        "columns": {a: b for a, b in cols},
                    }
                    if cols
                    else "no such table"
                )
        return out

    def t_explain_block(self, block: str) -> dict:
        b = block.upper().strip()
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            d14 = day - timedelta(days=14)
            est = c.execute(
                "SELECT attribute, round(value::numeric, 3)::float, round(sd::numeric, 3)::float FROM twin_state"
                " WHERE entity = %s AND source = 'estimated' ORDER BY time DESC LIMIT 6",
                (f"block:{b}",),
            ).fetchall()
            fc = c.execute(
                "SELECT target_day, round(value::numeric, 3)::float, detail->>'available' FROM twin_forecasts"
                " WHERE model = 'soil_moisture' AND entity = %s AND made_on = (SELECT max(made_on) FROM twin_forecasts"
                " WHERE model = 'soil_moisture' AND made_on <= %s) ORDER BY target_day",
                (f"block:{b}", day),
            ).fetchall()
            rain = c.execute(
                "SELECT day, rain_mm FROM weather_register WHERE day > %s AND day <= %s ORDER BY day",
                (d14, day),
            ).fetchall()
            irr = c.execute(
                "SELECT start_at, params, status, note FROM control_log WHERE kind = 'order'"
                " AND params->>'action' = 'irrigate' AND params->>'block' = %s AND start_at > %s ORDER BY start_at DESC LIMIT 5",
                (b, now - timedelta(days=30)),
            ).fetchall()
            pol = c.execute(
                "SELECT params FROM control_log WHERE kind = 'policy' AND status = 'active'"
                " AND (params ? 'dry_irrigation' OR params ? 'dry_stress_threshold')"
            ).fetchall()
            probe = c.execute(
                "SELECT d.bucket::date, round(d.avg_value::numeric, 3)::float FROM sensor_readings_daily d JOIN sensors s"
                " ON s.id = d.sensor_id WHERE s.code = %s AND d.bucket > %s AND d.bucket <= %s ORDER BY 1",
                (f"FS-{b}-soil_moisture", d14, now),
            ).fetchall()
            alerts = c.execute(
                "SELECT raised_at, severity, title, evidence FROM twin_alerts WHERE resolved_at IS NULL"
                " AND (entity LIKE %s OR entity LIKE %s OR entity LIKE %s) ORDER BY raised_at DESC LIMIT 8",
                (f"block:{b}", f"crop:{b}-%", f"%FS-{b}%"),
            ).fetchall()
            risk = c.execute(
                "SELECT model, entity, round(value::numeric, 2)::float FROM twin_forecasts WHERE model IN ('rust_risk', 'borer_risk')"
                " AND entity LIKE %s AND made_on = (SELECT max(made_on) FROM twin_forecasts WHERE model = 'borer_risk' AND made_on <= %s)",
                (f"crop:{b}-%", day),
            ).fetchall()
            scout = c.execute(
                "SELECT source, count(*), round(avg((rust_class >= 2)::int)::numeric, 3)::float,"
                " round(avg(bored_of_30 / 30.0)::numeric, 3)::float FROM plant_observations WHERE tag LIKE %s"
                " AND day > %s AND day <= %s GROUP BY 1",
                (f"{b}-%", d14, day),
            ).fetchall()
            life = c.execute(
                "SELECT event, count(*) FROM plant_events WHERE tag LIKE %s AND day > %s AND day <= %s GROUP BY 1",
                (f"{b}-%", day - timedelta(days=90), day),
            ).fetchall()
            info = c.execute(
                "SELECT name, area_acres, slope, soil, shade_pct FROM blocks WHERE code = %s", (b,)
            ).fetchone()
        avail = next((v for w, v, _ in est if w == "available_water"), None)
        level = (
            None
            if avail is None
            else "stressed (bushes wilting by midday)"
            if avail < 0.15
            else "drying (watch it)"
            if avail < 0.3
            else "fine"
            if avail <= 1.0
            else "wet (above field capacity)"
        )
        stress_day = next((d for d, _, a in fc if a is not None and float(a) < 0.15), None)
        rain_14 = sum(r for _, r in rain)
        with self._conn() as c:
            last_rain = c.execute(
                "SELECT day, rain_mm FROM weather_register WHERE rain_mm >= 1 AND day <= %s"
                " ORDER BY day DESC LIMIT 1",
                (day,),
            ).fetchone()
        rainy = [d for d, r in rain if r >= 1]
        dry_policy = any((p or {}).get("dry_irrigation") for (p,) in pol)
        facts = [
            f"available water is {avail:.0%} of what the soil can hold: {level}"
            if avail is not None
            else "no twin estimate yet",
            f"forecast: stressed by {stress_day} unless it rains or is irrigated"
            if stress_day
            else "forecast: not stressed in the next 7 days",
            f"rain in the last 14 days: {rain_14:.0f} mm"
            + (f", last on {max(rainy)}" if rainy else ", no rain day"),
            f"last rain (1 mm+): {last_rain[0]} ({last_rain[1]:.0f} mm), {(day - last_rain[0]).days} days ago"
            if last_rain
            else "no rain on record",
            f"irrigation orders in the last 30 days: {len(irr)}" + ("" if irr else " (none)"),
            "dry-season irrigation rule: " + ("on" if dry_policy else "off (the estate's default)"),
            f"open alerts: {len(alerts)}",
        ]
        # A diagnosis, worked out here (not left to the model): what is driving the water level.
        dry_days = (day - last_rain[0]).days if last_rain else None
        if avail is not None and avail < 0.3:
            why = []
            if dry_days is None or dry_days >= 10:
                why.append(
                    f"no rain for {dry_days} days (since {last_rain[0]})"
                    if last_rain
                    else "no rain on record"
                )
            elif rain_14 < 20:
                why.append(f"little rain: {rain_14:.0f} mm in 14 days")
            if not irr:
                why.append("no irrigation in the last 30 days")
            if not dry_policy:
                why.append("dry-season irrigation is off, so nothing waters it automatically")
            diagnosis = (
                "short of water because: " + "; ".join(why)
                if why
                else "short of water despite rain/irrigation: check the probe and drainage"
            )
        elif avail is not None:
            diagnosis = "not short of water"
        else:
            diagnosis = "unknown (no estimate)"
        return {
            "source": "twin (estimates, forecasts, alerts) + records (rain, irrigation, probe, scouting, plant events)",
            "today": day.isoformat(),
            "diagnosis": diagnosis,
            "summary": facts,
            "block": dict(
                zip(
                    ("name", "acres", "slope", "soil", "shade_pct"),
                    map(_plain, info or ()),
                    strict=False,
                )
            ),
            "soil_water_twin_estimate": [{"what": a, "value": v, "sd": s} for a, v, s in est],
            "soil_water_forecast": [
                {"day": d.isoformat(), "m3_m3": v, "available_share": a} for d, v, a in fc
            ],
            "rain_last_14_days_mm": {d.isoformat(): r for d, r in rain},
            "irrigation_orders_30d": [
                {"at": _plain(t), "params": p, "status": s, "note": n} for t, p, s, n in irr
            ],
            "irrigation_policies": [p for (p,) in pol] or "default: dry-season irrigation off",
            "probe_daily_mean_m3_m3": {d.isoformat(): v for d, v in probe},
            "open_alerts": [
                {"at": _plain(t), "severity": s, "title": ti, "evidence": e}
                for t, s, ti, e in alerts
            ],
            "pest_risk_4_weeks": [{"model": m, "unit": e, "chance": v} for m, e, v in risk],
            "scouting_14d": [
                {"by": s, "plants": n, "rust_grade2plus_share": r, "bored_share": bo}
                for s, n, r, bo in scout
            ],
            "plant_life_events_90d": dict(life),
            "note": "available_share = water the bushes can use (0 at wilting point, 1 at field capacity); under 0.15 they're stressed",
        }

    def t_explain_hive(self, hive: str) -> dict:
        h = hive.upper().strip()
        if re.fullmatch(r"HV-?\d+", h):
            h = f"HV-{int(re.sub(r'\D', '', h)):02d}"
        with self._conn() as c:
            day = estate_now(c).date()
            hid = c.execute("SELECT id FROM hives WHERE code = %s", (h,)).fetchone()
            if not hid:
                raise ValueError(f"no hive {h}")
            hid = hid[0]
            col = c.execute(
                "SELECT established_on, ended_on, end_reason, origin FROM bee_colonies WHERE hive_id = %s ORDER BY established_on",
                (hid,),
            ).fetchall()
            ins = c.execute(
                "SELECT inspected_on, frames, stores_kg FROM hive_inspections WHERE hive_id = %s AND inspected_on <= %s ORDER BY inspected_on DESC LIMIT 8",
                (hid, day),
            ).fetchall()
            fed = c.execute(
                "SELECT fed_on, sugar_kg, reason FROM hive_feedings WHERE hive_id = %s AND fed_on <= %s ORDER BY fed_on DESC LIMIT 6",
                (hid, day),
            ).fetchall()
            hon = c.execute(
                "SELECT harvested_on, honey_kg FROM honey_harvests WHERE hive_id = %s AND harvested_on <= %s ORDER BY harvested_on DESC LIMIT 6",
                (hid, day),
            ).fetchall()
            est = c.execute(
                "SELECT attribute, round(value::numeric, 2)::float, round(sd::numeric, 2)::float FROM twin_state WHERE entity = %s"
                " AND source = 'estimated' ORDER BY time DESC LIMIT 4",
                (f"hive:{h}",),
            ).fetchall()
            al = c.execute(
                "SELECT raised_at, resolved_at, title, evidence FROM twin_alerts WHERE entity = %s ORDER BY raised_at DESC LIMIT 6",
                (f"hive:{h}",),
            ).fetchall()
            fc = c.execute(
                "SELECT target_day, round(value::numeric, 2)::float FROM twin_forecasts WHERE model = 'hive_stores' AND entity = %s"
                " AND made_on <= %s ORDER BY made_on DESC LIMIT 1",
                (f"hive:{h}", day),
            ).fetchall()
            all_end = c.execute(
                "SELECT end_reason, count(*) FROM bee_colonies WHERE ended_on IS NOT NULL GROUP BY 1"
            ).fetchall()
        return {
            "source": "records (colonies, inspections, feedings, harvests) + twin (estimates, alerts, forecast)",
            "hive": h,
            "colonies": [
                {"established": _plain(a), "ended": _plain(b), "why": r, "origin": o}
                for a, b, r, o in col
            ],
            "inspections": [
                {"day": d.isoformat(), "frames": f, "stores_kg": _plain(s)} for d, f, s in ins
            ],
            "feedings": [
                {"day": d.isoformat(), "sugar_kg": _plain(k), "why": r} for d, k, r in fed
            ],
            "harvests": [{"day": d.isoformat(), "honey_kg": _plain(k)} for d, k in hon],
            "twin_estimate": [{"what": a, "value": v, "sd": s} for a, v, s in est],
            "stores_forecast": [{"day": d.isoformat(), "kg": v} for d, v in fc],
            "alerts": [
                {"raised": _plain(a), "resolved": _plain(b), "title": t, "evidence": e}
                for a, b, t, e in al
            ],
            "estate_colony_endings": dict(all_end),
            "background": "Apis cerana colonies abscond when stores run out (dearth, after harvests that leave too little), "
            "with disturbance, pests (wax moth), disease, or a failing queen; feeding sugar in a dearth and "
            "leaving enough honey reduce it.",
        }

    def t_plant_history(self, tag: str) -> dict:
        t = tag.upper().strip()
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            ev = c.execute(
                "SELECT day, event, cause FROM plant_events WHERE tag = %s AND day <= %s ORDER BY day",
                (t, day),
            ).fetchall()
            obs = c.execute(
                "SELECT day, observer, source, seen, rust_class, bored_of_30 FROM plant_observations WHERE tag = %s"
                " AND day <= %s ORDER BY day DESC LIMIT 6",
                (t, day),
            ).fetchall()
            tw = c.execute(
                "SELECT rust_class, p_rust2, borer, last_seen, seen_by FROM twin_plants WHERE tag = %s",
                (t,),
            ).fetchone()
            tr = c.execute(
                "SELECT time, status, health, rust, borer, age_years FROM plant_state WHERE tag = %s AND time <= %s"
                " ORDER BY time DESC LIMIT 1",
                (t, now),
            ).fetchone()
        if not (ev or obs or tw or tr):
            raise ValueError(f"no plant with tag {t}")
        return {
            "records": {
                "life": [{"day": d.isoformat(), "event": e, "cause": ca} for d, e, ca in ev],
                "scouting": [
                    dict(
                        zip(
                            ("day", "observer", "source", "seen", "rust_class", "bored_of_30"),
                            map(_plain, o),
                            strict=True,
                        )
                    )
                    for o in obs
                ],
            },
            "twin": dict(
                zip(
                    ("rust_grade", "p_rust2", "borer", "last_seen", "seen_by"),
                    map(_plain, tw),
                    strict=True,
                )
            )
            if tw
            else None,
            "truth": dict(
                zip(
                    ("snapshot", "status", "health", "rust", "borer", "age_years"),
                    map(_plain, tr),
                    strict=True,
                )
            )
            if tr
            else None,
        }

    def t_blocks_summary(self) -> dict:
        """One row per block: what's wrong where (for 'which block has the most ...')."""
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            rows = c.execute(
                """
                WITH sc AS (
                  SELECT split_part(tag, '-', 1) b, avg((rust_class >= 2)::int) FILTER (WHERE rust_class IS NOT NULL) rust,
                         avg(bored_of_30 / 30.0) FILTER (WHERE bored_of_30 IS NOT NULL) bored, count(*) n
                  FROM plant_observations WHERE day > %(d28)s AND day <= %(d)s AND source IN ('person', 'rover') GROUP BY 1),
                tw AS (SELECT split_part(tag, '-', 1) b, avg(p_rust2) p2 FROM twin_plants GROUP BY 1),
                dead AS (SELECT split_part(tag, '-', 1) b, count(*) n FROM (SELECT DISTINCT ON (tag) tag, event FROM plant_events
                          WHERE day <= %(d)s ORDER BY tag, day DESC, id DESC) e WHERE event IN ('died', 'uprooted') GROUP BY 1),
                aw AS (SELECT DISTINCT ON (entity) split_part(entity, ':', 2) b, value FROM twin_state
                       WHERE attribute = 'available_water' AND source = 'estimated' AND time <= %(now)s ORDER BY entity, time DESC),
                al AS (SELECT split_part(split_part(entity, ':', 2), '-', 1) b, count(*) n FROM twin_alerts
                       WHERE resolved_at IS NULL AND raised_at <= %(now)s AND (entity LIKE 'block:%%' OR entity LIKE 'crop:%%') GROUP BY 1)
                SELECT bl.code, bl.area_acres, bl.shade_pct, round(sc.rust::numeric, 3)::float, round(sc.bored::numeric, 3)::float, sc.n,
                       round(tw.p2::numeric, 3)::float, round(aw.value::numeric, 2)::float, coalesce(dead.n, 0), coalesce(al.n, 0)
                FROM blocks bl LEFT JOIN sc ON sc.b = bl.code LEFT JOIN tw ON tw.b = bl.code LEFT JOIN dead ON dead.b = bl.code
                LEFT JOIN aw ON aw.b = bl.code LEFT JOIN al ON al.b = bl.code ORDER BY length(bl.code), bl.code
                """,
                {"d": day, "d28": day - timedelta(days=28), "now": now},
            ).fetchall()
        cols = (
            "block",
            "area_acres",
            "shade_pct",
            "rust_share_scouted_28d",
            "borer_share_scouted_28d",
            "plants_scouted_28d",
            "twin_rust_grade2plus_chance",
            "available_water_share",
            "dead_or_gap_plants",
            "open_alerts",
        )
        return {
            "source": "records (scouting by people and the rover, plant events) + twin (per-plant rust, soil water, alerts)",
            "today": day.isoformat(),
            "blocks": [dict(zip(cols, map(_plain, r), strict=True)) for r in rows],
            "how_to_read": "shares are 0-1 (0.25 = 25% of scouted plants at rust grade 2+, or 25% of berries bored); "
            "available water under 0.15 = stressed",
        }

    def t_plant_inventory(self, block: str = "") -> dict:
        """What grows where: every species, planted places, living vs dead/empty, causes of death.
        One block (B1..B10), or the whole estate when block is empty or 'all'."""
        b = (block or "").upper().strip()
        whole = b in ("", "ALL", "ESTATE", "WHOLE ESTATE")
        with self._conn() as c:
            day = estate_now(c).date()
            if whole:
                info = (
                    None,
                    "the whole estate",
                    float(c.execute("SELECT sum(area_acres) FROM blocks").fetchone()[0]),
                    None,
                )
            else:
                info = c.execute(
                    "SELECT id, name, area_acres, shade_pct FROM blocks WHERE code = %s", (b,)
                ).fetchone()
                if not info:
                    raise ValueError(
                        f"no block {b} (blocks are B1..B10; leave block empty for the whole estate)"
                    )
            where = "" if whole else "WHERE p.block_id = %(b)s"
            rows = c.execute(
                f"""
                WITH last AS (SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= %(d)s
                              ORDER BY tag, day DESC, id DESC)
                SELECT s.category, s.code, s.common_name, count(*) planted,
                       count(*) FILTER (WHERE l.event IN ('died', 'uprooted')) dead_or_empty,
                       count(*) FILTER (WHERE l.event = 'replanted') replanted
                FROM plants p JOIN species s ON s.id = p.species_id LEFT JOIN last l ON l.tag = p.tag
                {where} GROUP BY 1, 2, 3 ORDER BY 1, 4 DESC
                """,
                {"d": day, "b": info[0]},
            ).fetchall()
            causes = c.execute(
                "SELECT cause, count(*) FROM plant_events WHERE event = 'died' AND day <= %(d)s"
                + ("" if whole else " AND tag LIKE %(t)s")
                + " GROUP BY 1 ORDER BY 2 DESC",
                {"d": day, "t": f"{b}-%"},
            ).fetchall()
            per_block = None
            if whole:
                per_block = {
                    code: {"coffee": cf, "dead_or_empty_now": de}
                    for code, cf, de in c.execute(
                        """WITH last AS (SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= %(d)s
                                     ORDER BY tag, day DESC, id DESC)
                       SELECT bl.code, count(*) FILTER (WHERE s.category = 'coffee'),
                              count(*) FILTER (WHERE l.event IN ('died', 'uprooted'))
                       FROM plants p JOIN blocks bl ON bl.id = p.block_id JOIN species s ON s.id = p.species_id
                       LEFT JOIN last l ON l.tag = p.tag GROUP BY 1 ORDER BY length(bl.code), bl.code""",
                        {"d": day},
                    )
                }
        species = [
            {
                "category": cat,
                "code": code,
                "name": n,
                "planted_places": pl,
                "dead_or_empty_now": de,
                "living_now": pl - de,
                "replanted_so_far": rp,
            }
            for cat, code, n, pl, de, rp in rows
        ]
        keys = ("planted_places", "dead_or_empty_now", "living_now")
        total = {}
        for x in species:
            t = total.setdefault(x["category"], dict.fromkeys(keys, 0))
            for k in keys:
                t[k] += x[k]
        everything = {k: sum(t[k] for t in total.values()) for k in keys}
        where_txt = "the whole estate" if whole else b
        headline = [
            f"{where_txt}: {everything['planted_places']:,} planted places in all, {everything['living_now']:,} living now"
        ]
        for cat in ("coffee", "intercrop", "shade"):
            if cat in total:
                names = ", ".join(
                    f"{x['name']} {x['planted_places']:,}" for x in species if x["category"] == cat
                )
                t = total[cat]
                headline.append(
                    f"{cat}: {t['planted_places']:,} planted, {t['living_now']:,} living, "
                    f"{t['dead_or_empty_now']:,} dead or empty ({names})"
                )
            else:
                headline.append(f"{cat}: none in {where_txt}")
        acres = float(info[2])
        coffee = total.get("coffee", {}).get("planted_places", 0)
        out = {
            "source": "records (the plant register and plant events)",
            "where": "whole estate" if whole else b,
            "name": info[1],
            "today": day.isoformat(),
            "area_acres": acres,
            "headline": headline,
            "all_plants": everything,
            "by_category": total,
            "by_species": species,
            "deaths_so_far_by_cause": dict(causes),
            "coffee_per_acre": round(coffee / acres) if acres else None,
            "how_to_read": "planted_places = places in the register; living_now = planted places minus those dead "
            "or uprooted and not yet replanted. Coffee = Arabica + Robusta.",
        }
        if not whole:
            out["shade_pct"] = info[3]
        if per_block:
            out["per_block"] = per_block
        return out

    def t_workers(self) -> dict:
        """The workforce: roles, employment types, and who is at work today."""
        with self._conn() as c:
            now = estate_now(c)
            roles = c.execute(
                "SELECT role, employment_type, count(*) FROM workers GROUP BY 1, 2 ORDER BY 3 DESC"
            ).fetchall()
            last = c.execute(
                "SELECT max(time) FROM entity_state WHERE entity LIKE 'worker:%%' AND time <= %s",
                (now,),
            ).fetchone()[0]
            today = (
                dict(
                    c.execute(
                        "SELECT status, count(*) FROM entity_state WHERE time = %s AND entity LIKE 'worker:%%'"
                        " GROUP BY 1",
                        (last,),
                    ).fetchall()
                )
                if last
                else {}
            )
            by_role_today = c.execute(
                "SELECT w.role, count(*) FILTER (WHERE e.status = 'at work'), count(*) FROM workers w"
                " LEFT JOIN entity_state e ON e.entity = 'worker:' || w.code AND e.time = %s GROUP BY 1 ORDER BY 3 DESC",
                (last,),
            ).fetchall()
        by_role: dict = {}
        for r, et, n in roles:
            by_role.setdefault(r, {"total": 0})["total"] += n
            by_role[r][et] = n
        return {
            "source": "records (the worker register and the daily muster)",
            "workers_total": sum(n for *_, n in roles),
            "by_role": by_role,
            "status_on": _plain(last),
            "status_today": today,
            "at_work_by_role_today": {r: {"at_work": a, "of": n} for r, a, n in by_role_today},
        }

    def t_herd(self) -> dict:
        """The cattle: every animal, its status, and its milk (yesterday, last 7 and 30 days)."""
        with self._conn() as c:
            day = estate_now(c).date()
            rows = c.execute(
                """SELECT c.code, c.name, c.sex, c.breed, c.born_on, c.status,
                          sum(m.litres) FILTER (WHERE m.milked_on = %(d1)s),
                          sum(m.litres) FILTER (WHERE m.milked_on > %(d7)s AND m.milked_on <= %(d)s),
                          sum(m.litres) FILTER (WHERE m.milked_on > %(d30)s AND m.milked_on <= %(d)s)
                   FROM cattle c LEFT JOIN milkings m ON m.cattle_id = c.id
                   GROUP BY c.id ORDER BY 8 DESC NULLS LAST, c.code""",
                {
                    "d": day,
                    "d1": day - timedelta(days=1),
                    "d7": day - timedelta(days=7),
                    "d30": day - timedelta(days=30),
                },
            ).fetchall()
            state = dict(
                c.execute(
                    "SELECT DISTINCT ON (entity) split_part(entity, ':', 2), status FROM entity_state"
                    " WHERE entity LIKE 'animal:%%' AND time::date <= %s ORDER BY entity, time DESC",
                    (day,),
                ).fetchall()
            )
        animals = [
            {
                "code": code,
                "name": n,
                "sex": sx,
                "breed": br,
                "born": _plain(bo),
                "register_status": st,
                "today": state.get(code),
                "milk_yesterday_l": _plain(y),
                "milk_last_7_days_l": _plain(w),
                "milk_last_30_days_l": _plain(m),
            }
            for code, n, sx, br, bo, st, y, w, m in rows
        ]
        herd = [a for a in animals if a["register_status"] == "active"]
        return {
            "source": "records (the herd register, the milk book, the daily status)",
            "today": day.isoformat(),
            "animals_in_herd": len(herd),
            "milking_now": sum(1 for a in herd if a["today"] == "milking"),
            "milk_yesterday_l": round(sum(a["milk_yesterday_l"] or 0 for a in herd), 2),
            "milk_last_7_days_l": round(sum(a["milk_last_7_days_l"] or 0 for a in herd), 2),
            "animals": animals,
            "how_to_read": "animals are sorted by milk over the last 7 days, most first",
        }

    def t_hives(self) -> dict:
        """All 24 hives side by side: colony, latest inspection, stores, feeding, harvests, alerts."""
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            rows = c.execute(
                """
                SELECT h.code,
                  (SELECT bc.established_on FROM bee_colonies bc WHERE bc.hive_id = h.id AND bc.established_on <= %(d)s
                     AND (bc.ended_on IS NULL OR bc.ended_on > %(d)s) ORDER BY bc.established_on DESC LIMIT 1) colony_since,
                  (SELECT bc.end_reason || ' on ' || bc.ended_on FROM bee_colonies bc WHERE bc.hive_id = h.id
                     AND bc.ended_on <= %(d)s ORDER BY bc.ended_on DESC LIMIT 1) last_loss,
                  i.inspected_on, i.frames, i.stores_kg,
                  (SELECT max(f.fed_on) FROM hive_feedings f WHERE f.hive_id = h.id AND f.fed_on <= %(d)s) last_fed,
                  (SELECT coalesce(sum(f.sugar_kg), 0) FROM hive_feedings f WHERE f.hive_id = h.id
                     AND f.fed_on > %(d30)s AND f.fed_on <= %(d)s) sugar_30d,
                  (SELECT max(x.harvested_on) FROM honey_harvests x WHERE x.hive_id = h.id AND x.harvested_on <= %(d)s) last_harvest,
                  (SELECT count(*) FROM twin_alerts a WHERE a.entity = 'hive:' || h.code AND a.resolved_at IS NULL
                     AND a.raised_at <= %(now)s) alerts
                FROM hives h
                LEFT JOIN LATERAL (SELECT inspected_on, frames, stores_kg FROM hive_inspections WHERE hive_id = h.id
                     AND inspected_on <= %(d)s ORDER BY inspected_on DESC LIMIT 1) i ON true
                ORDER BY h.code
                """,
                {"d": day, "now": now, "d30": day - timedelta(days=30)},
            ).fetchall()
        empty = "EMPTY (no colony)"
        hives = [
            {
                "hive": code,
                "colony": f"yes, since {since}" if since else empty,
                "last_loss": loss,
                "last_inspection": _plain(ins),
                "frames": _plain(fr),
                "stores_kg": _plain(st),
                "last_fed": _plain(lf),
                "sugar_fed_last_30_days_kg": _plain(s30),
                "last_harvest": _plain(lh),
                "open_alerts": al,
            }
            for code, since, loss, ins, fr, st, lf, s30, lh, al in rows
        ]
        for h in (
            hives
        ):  # (an empty hive's last inspection belongs to the colony that left: not its stores now)
            if h["colony"] == empty:
                h["stores_kg"] = h["frames"] = None
                h["note"] = "no bees: nothing to feed or harvest"
        live = [h for h in hives if h["colony"] != empty and h["stores_kg"] is not None]
        low = sorted(live, key=lambda h: h["stores_kg"])[:3]
        return {
            "source": "records (colonies, inspections, feedings, harvests) + twin (alerts)",
            "today": day.isoformat(),
            "occupied": sum(h["colony"] != empty for h in hives),
            "empty": sum(h["colony"] == empty for h in hives),
            "lowest_stores_occupied": [
                f"{h['hive']}: {h['stores_kg']} kg on {h['last_inspection']}, sugar fed in the "
                f"last 30 days: {h['sugar_fed_last_30_days_kg']} kg"
                for h in low
            ],
            "hives": hives,
            "how_to_read": "'being fed' = sugar fed in the last 30 days; an empty hive has no stores to count",
        }

    def t_stores(self, item: str = "") -> dict:
        """Stock in the stores now (every item, or those matching a word), with reorder levels and recent use."""
        with self._conn() as c:
            now = estate_now(c)
            rows = c.execute(
                """SELECT i.code, i.name, i.category, i.unit, i.reorder_level,
                          coalesce(sum(m.quantity) FILTER (WHERE m.occurred_at <= %(now)s), 0),
                          coalesce(-sum(m.quantity) FILTER (WHERE m.reason = 'used' AND m.occurred_at > %(d30)s
                                                            AND m.occurred_at <= %(now)s), 0),
                          max(m.occurred_at) FILTER (WHERE m.reason = 'purchase' AND m.occurred_at <= %(now)s)
                   FROM inventory_items i LEFT JOIN inventory_movements m ON m.item_id = i.id
                   WHERE %(q)s = '' OR i.code ILIKE %(like)s OR i.name ILIKE %(like)s OR i.category ILIKE %(like)s
                   GROUP BY i.id ORDER BY i.category, i.code""",
                {
                    "now": now,
                    "d30": now - timedelta(days=30),
                    "q": item.strip(),
                    "like": f"%{item.strip()}%",
                },
            ).fetchall()
        items = [
            {
                "code": code,
                "name": n,
                "category": cat,
                "unit": u,
                "in_stock": _plain(q),
                "reorder_level": _plain(rl),
                "below_reorder": rl is not None and q < rl,
                "used_last_30_days": _plain(used),
                "last_bought": _plain(lb),
            }
            for code, n, cat, u, rl, q, used, lb in rows
        ]
        return {
            "source": "records (the stores ledger)",
            "items": items,
            "note": None
            if items
            else f"no stores item matches {item!r}; call stores with no item for the full list",
        }

    def t_machines(self) -> dict:
        with self._conn() as c:
            now = estate_now(c)
            day = now.date()
            down = c.execute(
                "SELECT DISTINCT ON (entity) entity, status, time FROM entity_state WHERE entity LIKE 'asset:%%'"
                " AND time <= %s ORDER BY entity, time DESC",
                (now,),
            ).fetchall()
            log = c.execute(
                "SELECT e.occurred_on, a.code, a.name, e.event_type, e.notes FROM asset_events e JOIN assets a"
                " ON a.id = e.asset_id WHERE e.occurred_on <= %s ORDER BY e.occurred_on DESC, e.id DESC LIMIT 15",
                (day,),
            ).fetchall()
        return {
            "source": "records (the machine log and daily status)",
            "today": day.isoformat(),
            "broken_down_now": [e.split(":")[1] for e, st, _ in down if st == "faulty"],
            "recent_log": [
                {"day": d.isoformat(), "machine": code, "name": n, "event": ev, "notes": no}
                for d, code, n, ev, no in log
            ],
            "how_to_read": "event 'failure' = it broke down; 'repair' = fixed; 'maintenance' = a routine service",
        }

    _MEASURES = {
        "milk_l": "SELECT sum(litres)::float FROM milkings WHERE milked_on BETWEEN %s AND %s",
        "rain_mm": "SELECT sum(rain_mm)::float FROM weather_register WHERE day BETWEEN %s AND %s",
        "picked_kg": "SELECT sum(picked_kg)::float FROM picking_register WHERE picked_on BETWEEN %s AND %s",
        "honey_kg": "SELECT sum(honey_kg)::float FROM honey_harvests WHERE harvested_on BETWEEN %s AND %s",
        "workers_at_work": "SELECT count(*)::float / greatest(1, count(DISTINCT time::date)) FROM entity_state"
        " WHERE entity LIKE 'worker:%%' AND status = 'at work' AND time::date BETWEEN %s AND %s",
        "alerts_raised": "SELECT count(*)::float FROM twin_alerts WHERE raised_at::date BETWEEN %s AND %s",
    }

    def t_compare_periods(
        self, measure: str, a_from: str, b_from: str, a_to: str = "", b_to: str = ""
    ) -> dict:
        if measure not in self._MEASURES:
            raise ValueError(
                f"measure: one of {', '.join(self._MEASURES)}. For rust, borer, soil water or dead plants by block use blocks_summary; for anything else, query_sql"
            )
        a0, b0 = date.fromisoformat(a_from), date.fromisoformat(b_from)
        a1, b1 = date.fromisoformat(a_to) if a_to else a0, date.fromisoformat(b_to) if b_to else b0
        with self._conn() as c:
            day = estate_now(c).date()
            va = c.execute(self._MEASURES[measure], (a0, min(a1, day))).fetchone()[0]
            vb = c.execute(self._MEASURES[measure], (b0, min(b1, day))).fetchone()[0]
        out = {
            "source": "records",
            "measure": measure,
            "a": {"from": a0.isoformat(), "to": a1.isoformat(), "value": _plain(va)},
            "b": {"from": b0.isoformat(), "to": b1.isoformat(), "value": _plain(vb)},
        }
        if va is not None and vb is not None:
            out["difference_b_minus_a"] = round(vb - va, 3)
            out["change_pct"] = round(100 * (vb - va) / va, 1) if va else None
        if max(a1, b1) > day:
            out["note"] = f"today is {day}: nothing after it is counted"
        return out

    def t_twin_and_models(self, topic: str = "") -> dict:
        from pathlib import Path

        out: dict = {"source": "twin (its own scores) + truth (where graded against it)"}
        m = Path("data/ml/metrics.json")
        if m.exists() and (not topic or topic in ("models", "forecasts")):
            metrics = json.loads(m.read_text())
            out["ml_models"] = {
                k: {
                    "predicts": r.get("target"),
                    "best_model": r.get("best"),
                    "best_baseline": r.get("best_baseline"),
                    "skill_vs_baseline": round(
                        next((x["skill"] for x in r["rows"] if x["model"] == r["best"]), 0) or 0, 3
                    ),
                    "trained_rows": r.get("n_train"),
                }
                for k, r in metrics.items()
            }
        if self.live is not None or True:
            from coffwe.twin.views import forecast_score, scouting_score

            with self._conn() as c:
                now = estate_now(c)
            if not topic or topic in ("forecasts", "models"):
                out["live_scoreboard"] = forecast_score(self.db_url, now)["models"]
            if not topic or topic == "scouting":
                s = scouting_score(self.db_url, now)
                out["scouting"] = {"devices": s["devices"], "per_plant_twin": s["plants"]}
        if self.live is not None and (not topic or topic == "twin"):
            from coffwe.twin.views import latest_estimates, score

            est = latest_estimates(self.db_url, now)
            sc = score(est, self.live.truth_snapshot())
            out["twin_estimates_vs_truth"] = sc.get("summary")
        out["brains"] = (
            "the twin's filters (soil water, crop, cows, hives, per plant), its sensor diagnosis, "
            "reconciliation, alerts, 15 ML forecast models (weather, soil, pests, picking, yield, "
            "machines, drying, milk, hives), the what-if planner"
        )
        return out

    def t_latest(self, what: str, model: str = "", entity: str = "") -> dict:
        with self._conn() as c:
            now = estate_now(c)
            if what == "forecasts":
                q = (
                    "SELECT model, entity, target_day, round(value::numeric, 3)::float AS value, lo, hi FROM twin_forecasts"
                    " WHERE (model, made_on) IN (SELECT model, max(made_on) FROM twin_forecasts"
                    " WHERE made_on <= %s GROUP BY model)"
                )
                args: list = [now.date()]
                if model:
                    q += " AND model = %s"
                    args.append(model)
                if entity:
                    q += " AND entity LIKE %s"
                    args.append(f"{entity}%")
                return {
                    "source": "twin",
                    "rows": _rows(
                        c.execute(q + " ORDER BY model, entity, target_day LIMIT 80", args)
                    ),
                }
            if what == "alerts":
                q = "SELECT raised_at, category, severity, entity, title, evidence FROM twin_alerts WHERE resolved_at IS NULL AND raised_at <= %s"
                args = [now]
                if entity:
                    q += " AND entity LIKE %s"
                    args.append(f"%{entity}%")
                return {
                    "source": "twin",
                    "rows": _rows(c.execute(q + " ORDER BY raised_at DESC LIMIT 60", args)),
                }
            if what == "twin":
                return {
                    "source": "twin",
                    "rows": _rows(
                        c.execute(
                            "SELECT DISTINCT ON (entity, attribute) entity, attribute, round(value::numeric, 3)::float AS value,"
                            " round(sd::numeric, 3)::float AS sd, time FROM twin_state WHERE source = 'estimated' AND entity LIKE %s"
                            " AND time <= %s ORDER BY entity, attribute, time DESC LIMIT 80",
                            (f"{entity}%", now),
                        )
                    ),
                }
        raise ValueError("what: forecasts | alerts | twin")

    def t_truth_now(self, entity: str) -> dict:
        if self.live is None:
            raise ValueError("the simulator's truth is only available inside the live app")
        snap = self.live.truth_snapshot()
        got = {k: v for k, v in snap.items() if k == entity or k.startswith(entity)}
        return {
            "source": "truth (the simulator's answer key; a real estate couldn't know this)",
            "truth": got or f"nothing for {entity}",
        }

    def t_draft_order(self, action: str, params: dict, reason: str, on_day: str = "") -> dict:
        p = dict(params or {}) | {"action": action}
        if self.live is not None:
            from coffwe.live.service import validate_control

            with self.live.lock:
                now = self.live.s.estate.now
            start = (
                datetime.combine(date.fromisoformat(on_day), datetime.min.time(), tzinfo=IST)
                if on_day
                else now
            )
            validate_control("order", p, start, None)  # (raises ValueError when the order is wrong)
        did = max(self.drafts, default=0) + 1
        self.drafts[did] = {
            "id": did,
            "params": p,
            "on_day": on_day or None,
            "reason": reason,
            "status": "draft",
        }
        return {
            "draft": self.drafts[did],
            "note": "a draft: the user must press Confirm in the chat to send it",
        }


def _strip_strings(q: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", q)


def _sources(q: str) -> str:
    used = {t for t in TABLES if re.search(rf"\b{t}\b", q, re.I)}
    kinds = sorted({TABLES[t][0] for t in used})
    return " + ".join(kinds) or "records"
