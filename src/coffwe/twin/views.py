"""What the app shows of the twin's beliefs (M4e): the latest estimates, the
reconciliation log, and -- because this estate is simulated -- a truth-vs-twin score."""

from datetime import datetime

import numpy as np
import psycopg

# attribute -> (category shown in the score, truth key)
SCORED = {
    ("block", "soil_moisture"): "Soil water (m³/m³)",
    ("crop", "hanging_kg"): "Ripe + over-ripe cherry hanging (kg)",
    ("hive", "stores_kg"): "Hive stores (kg)",
    ("hive", "strength_frames"): "Hive strength (frames)",
    ("animal", "weight_kg"): "Cow weight (kg)",
    ("animal", "milk_l_day"): "Milk (L/day)",
}


def latest_estimates(db_url: str, now: datetime) -> dict[str, dict]:
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT DISTINCT ON (entity, attribute) entity, attribute, value, sd, time"
            " FROM twin_state WHERE source = 'estimated' AND time <= %s"
            " AND time > %s - interval '3 days' ORDER BY entity, attribute, time DESC",
            (now, now),
        ).fetchall()
    out: dict[str, dict] = {}
    for entity, attr, value, sd, t in rows:
        out.setdefault(entity, {})[attr] = {"value": value, "sd": sd, "time": t.isoformat()}
    return out


def events(db_url: str, now: datetime, limit: int) -> list[dict]:
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT id, time, entity, kind, amount, unit, status, detail FROM twin_events"
            " WHERE time <= %s ORDER BY time DESC, id DESC LIMIT %s",
            (now, limit),
        ).fetchall()
    return [
        {
            "id": i,
            "time": t.isoformat(),
            "entity": e,
            "kind": k,
            "amount": a,
            "unit": u,
            "status": s,
            "detail": d,
        }
        for i, t, e, k, a, u, s, d in rows
    ]


def score(est: dict[str, dict], truth: dict[str, dict]) -> dict:
    """Per entity: twin value +- sd vs the truth; per category: error and coverage."""
    rows, cats = [], {}
    for entity, attrs in est.items():
        kind = entity.split(":")[0]
        for attr, e in attrs.items():
            cat = SCORED.get((kind, attr))
            t = truth.get(entity, {}).get(attr)
            if cat is None or t is None or e["sd"] is None:
                continue
            err = e["value"] - t
            inside = abs(err) <= 2 * e["sd"] + 1e-9
            rows.append(
                {
                    "entity": entity,
                    "attribute": attr,
                    "twin": e["value"],
                    "sd": e["sd"],
                    "truth": t,
                    "error": err,
                    "inside_2sd": inside,
                }
            )
            cats.setdefault(cat, []).append((err, inside, t))
    summary = {
        cat: {
            "n": len(v),
            "rmse": float(np.sqrt(np.mean([x[0] ** 2 for x in v]))),
            "mean_truth": float(np.mean([abs(x[2]) for x in v])),
            "coverage_2sd": float(np.mean([x[1] for x in v])),
        }
        for cat, v in cats.items()
    }
    return {"summary": summary, "rows": rows}
