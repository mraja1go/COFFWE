"""Where people, cattle and vehicles are -- as the estate's trackers report it (twin side).

A worker's badge only tells which gateway zone heard it (the housing, the core, a block),
so the twin places them at the zone's centre with an uncertainty radius; vehicles and
cow collars send GPS fixes (a point, a few metres off). Only pings that have *arrived*
by the estate's "now" count, and anything older than two estate hours is stale.
"""

from datetime import datetime, timedelta
from functools import cache

import numpy as np
import psycopg

from coffwe.live.feed import tracker_zones
from coffwe.twin import world as W

STALE = timedelta(hours=2)


@cache
def zone_shapes() -> dict[str, tuple[float, float, float]]:
    """zone -> (centre x, centre y, radius m) (B10 spans two cells: their union)."""
    pts: dict[str, list] = {}
    for z, poly in tracker_zones():
        pts.setdefault(z, []).append(np.asarray(poly))
    out = {}
    for z, polys in pts.items():
        allp = np.vstack(polys)
        area = sum(W.polygon_area(p) for p in polys)
        out[z] = (float(allp[:, 0].mean()), float(allp[:, 1].mean()), float(np.sqrt(area / np.pi)))
    return out


def known_positions(db_url: str, now: datetime) -> list[dict]:
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT DISTINCT ON (entity) entity, device, measured_at, zone, x, y FROM tracker_pings"
            " WHERE received_at <= %s AND measured_at > %s ORDER BY entity, measured_at DESC",
            (now, now - STALE),
        ).fetchall()
    zones = zone_shapes()
    out = []
    for entity, device, at, zone, x, y in rows:
        rec = {
            "key": entity,
            "device": device,
            "measured_at": at.isoformat(),
            "age_min": round((now - at).total_seconds() / 60, 1),
            "zone": zone,
        }
        if x is not None:
            rec |= {"x": x, "y": y, "radius_m": 8.0 if device.startswith("COLLAR") else 4.0}
        elif zone in zones:
            zx, zy, r = zones[zone]
            rec |= {"x": zx, "y": zy, "radius_m": r}
        else:
            continue
        out.append(rec)
    return out
