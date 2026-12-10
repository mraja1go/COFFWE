"""The virtual world, persisted and served.

* `build_world` writes every placed entity to `world_entities` (replacing the old layout).
* `world_payload` is what the 3D view needs to draw the land: block outlines, the estate
  boundary, water, and a terrain height grid where every vertex knows what it is
  (a block, road/margin inside the estate, forest outside, the reservoir).
* `entity_detail` gathers everything known about one entity: its place, its record in
  the estate database, and its live picture from the twin.
"""

import json
from datetime import date

import numpy as np
import psycopg

from coffwe.estate_data import BLOCKS
from coffwe.twin import world as W
from coffwe.twin.placement import BUILDINGS, PILOT_BLOCKS, place_all

LAYOUT_VERSION = "estate-2"  # (M8: the scouting drone and rover)

# land classes in the terrain grid (>= 0: index into the block list)
OUTSIDE, ESTATE_GROUND, RESERVOIR = -1, -2, -3

# kind -> (table, key column) holding the entity's estate record
RECORDS = {
    "plant": ("plants", "tag"),
    "animal": ("cattle", "code"),
    "hive": ("hives", "code"),
    "asset": ("assets", "code"),
    "worker": ("workers", "code"),
    "station": ("sensor_stations", "code"),
}


def build_world(db_url: str, day: date) -> int:
    ents = place_all(day)
    rows = [
        (
            e.key,
            e.kind,
            e.code,
            e.name,
            e.area,
            e.group,
            round(e.x, 2),
            round(e.y, 2),
            round(e.z, 2),
            json.dumps(e.attrs),
            LAYOUT_VERSION,
        )
        for e in ents
    ]
    with psycopg.connect(db_url) as c:
        c.execute("DELETE FROM world_entities")
        with (
            c.cursor() as cur,
            cur.copy(
                "COPY world_entities (key, kind, code, name, area, group_label, x, y, z, attrs,"
                " layout_version) FROM STDIN"
            ) as copy,
        ):  # COPY streams rows in bulk: ~45k rows in well under a second
            for row in rows:
                copy.write_row(row)
    return len(rows)


def ensure_world(db_url: str) -> int | None:
    """Build the world if the table is empty or holds another layout version."""
    with psycopg.connect(db_url) as c:
        versions = {v for (v,) in c.execute("SELECT DISTINCT layout_version FROM world_entities")}
        if versions == {LAYOUT_VERSION}:
            return None
        day = c.execute("SELECT estate_today()").fetchone()[0]
    return build_world(db_url, day)


def _block_list() -> list[dict]:
    names = {b.code: b for b in BLOCKS}
    out = []
    for code, poly in W.shapes().items():
        base = "B10" if code.startswith("B10") else code
        b = names.get(base)
        out.append(
            {
                "cell": code,
                "code": base,
                "name": b.name if b else "Estate core",
                "acres": round(W.polygon_area(poly) / W.ACRE_M2, 2),
                "pilot": base in PILOT_BLOCKS or base == "CORE",
                "outline": np.round(poly, 1).tolist(),
            }
        )
    return out


def world_payload() -> dict:
    blocks = _block_list()
    grid = W.terrain_grid(step=5.0, margin=110.0)
    xs = grid["x0"] + grid["step"] * np.arange(grid["nx"])
    ys = grid["y0"] + grid["step"] * np.arange(grid["ny"])
    gx, gy = np.meshgrid(xs, ys)
    gx, gy = gx.ravel(), gy.ravel()
    cls = np.full(gx.shape, OUTSIDE, dtype=int)
    cls[W.point_in_polygon(gx, gy, W.estate_boundary())] = ESTATE_GROUND
    for i, b in enumerate(blocks):
        cls[W.point_in_polygon(gx, gy, np.array(b["outline"]))] = i
    cls[W.point_in_polygon(gx, gy, W.reservoir())] = RESERVOIR
    grid["cls"] = cls.tolist()
    from coffwe.twin.placement import _core_layout

    return {
        "name": "COFFWE (an imaginary estate)",
        "layout_version": LAYOUT_VERSION,
        "pilot": list(PILOT_BLOCKS) + ["CORE"],
        "blocks": blocks,
        "boundary": np.round(W.estate_boundary(), 1).tolist(),
        "streams": {k: np.round(v, 1).tolist() for k, v in W.streams().items()},
        "reservoir": np.round(W.reservoir(), 1).tolist(),
        "buildings": [
            {
                "code": code,
                "label": label,
                "x": round(x, 1),
                "y": round(y, 1),
                "w": w,
                "d": d,
                "h": h,
            }
            for code, (x, y, w, d, h, label) in _core_layout().items()
        ],
        "terrain": grid,
        "classes": {"outside": OUTSIDE, "estate_ground": ESTATE_GROUND, "reservoir": RESERVOIR},
        "building_specs": [b[0] for b in BUILDINGS],
    }


def entities_payload(db_url: str) -> dict:
    """All entities, column-wise (compact for ~12k rows)."""
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT key, kind, code, name, area, group_label, x, y, z, attrs FROM world_entities"
            " ORDER BY area, group_label, key"
        ).fetchall()
    cols = ["key", "kind", "code", "name", "area", "group", "x", "y", "z"]
    out = {c: [r[i] for r in rows] for i, c in enumerate(cols)}
    # the few attributes the 3D view needs to draw each entity
    out["species"] = [r[9].get("species") for r in rows]
    out["sub"] = [
        r[9].get("asset_type") or r[9].get("role") or r[9].get("station_type") for r in rows
    ]
    out["support"] = [r[9].get("support") for r in rows]
    out["born"] = [r[9].get("born_on") for r in rows]
    out["sex"] = [r[9].get("sex") for r in rows]
    return out


def entity_detail(db_url: str, key: str, live: dict | None) -> dict | None:
    with psycopg.connect(db_url) as c:
        row = c.execute(
            "SELECT kind, code, name, area, group_label, x, y, z, attrs FROM world_entities"
            " WHERE key = %s",
            (key,),
        ).fetchone()
        if row is None:
            return None
        kind, code, name, area, group, x, y, z, attrs = row
        record = None
        if kind in RECORDS:
            table, col = RECORDS[kind]
            got = c.execute(
                f"SELECT to_jsonb(t) - 'id' FROM {table} t WHERE {col} = %s", (code,)
            ).fetchone()  # table and column come from RECORDS, not from the request
            record = got[0] if got else None
        extra = {}
        if kind == "hive":
            col = c.execute(
                "SELECT bc.species_name, bc.established_on, bc.ended_on, bc.end_reason"
                " FROM bee_colonies bc JOIN hives h ON h.id = bc.hive_id WHERE h.code = %s"
                " ORDER BY bc.established_on DESC LIMIT 1",
                (code,),
            ).fetchone()
            if col:
                extra["colony"] = {
                    "species": col[0],
                    "established_on": str(col[1]),
                    "ended_on": str(col[2]) if col[2] else None,
                    "end_reason": col[3],
                }
        if kind == "animal":
            milk = c.execute(
                "SELECT max(m.milked_on), sum(m.litres) FILTER (WHERE m.milked_on >="
                " estate_today() - 7) FROM milkings m JOIN cattle k ON k.id = m.cattle_id"
                " WHERE k.code = %s AND m.milked_on <= estate_today()",
                (code,),
            ).fetchone()
            if milk and milk[0]:
                extra["milk"] = {
                    "last_milked_on": str(milk[0]),
                    "litres_last_7_days": float(milk[1] or 0),
                }
    live_part = {}
    if live:
        if area in live.get("blocks", {}):
            live_part["block_conditions"] = live["blocks"][area]
        if kind == "station" and code in live.get("stations", {}):
            live_part["station"] = live["stations"][code]
            live_part["readings"] = {
                v["measurement"]: {k: v[k] for k in ("value", "unit", "quality", "age_minutes")}
                for v in live.get("sensors", {}).values()
                if v["station"] == code
            }
    return {
        "key": key,
        "kind": kind,
        "code": code,
        "name": name,
        "area": area,
        "group": group,
        "position": {"x": x, "y": y, "elevation_m": z},
        "attrs": attrs,
        "record": record,
        **extra,
        "live": live_part,
    }


def area_detail(code: str, live: dict | None) -> dict:
    b = next((b for b in BLOCKS if b.code == code), None)
    out = {"code": code}
    if b:
        out |= {
            "name": b.name,
            "acres": float(b.area_acres),
            "slope": b.slope,
            "shade_pct": b.shade_pct,
            "elevation_m": [b.elevation_min_m, b.elevation_max_m],
            "pilot": code in PILOT_BLOCKS,
        }
    if live and code in live.get("blocks", {}):
        out["conditions"] = live["blocks"][code]
    return out
