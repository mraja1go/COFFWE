"""What the app shows of the twin's beliefs (M4e): the latest estimates, the
reconciliation log, and -- because this estate is simulated -- a truth-vs-twin score."""

from datetime import datetime, timedelta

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


# --- M5: alerts, the stores, and the diagnosis graded against the answer key ---------------


def alerts(db_url: str, now: datetime, resolved_days: int = 3) -> list[dict]:
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT id, raised_at, resolved_at, entity, kind, category, severity, title, evidence,"
            " quarantine, detail FROM twin_alerts WHERE raised_at <= %s AND (resolved_at IS NULL"
            " OR resolved_at > %s - make_interval(days => %s))"
            " ORDER BY (resolved_at IS NOT NULL), raised_at DESC LIMIT 400",
            (now, now, resolved_days),
        ).fetchall()
    keys = (
        "id",
        "raised_at",
        "resolved_at",
        "entity",
        "kind",
        "category",
        "severity",
        "title",
        "evidence",
        "quarantine",
        "detail",
    )
    out = []
    for r in rows:
        d = dict(zip(keys, r, strict=True))
        d["raised_at"] = d["raised_at"].isoformat()
        d["resolved_at"] = d["resolved_at"].isoformat() if d["resolved_at"] else None
        out.append(d)
    with psycopg.connect(db_url) as c:
        _link_orders(c, out)  # orders sent from an alert before it could be marked
        ids = [
            d["detail"]["actioned"]["control_id"]
            for d in out
            if (d["detail"] or {}).get("actioned")
        ]
        status = (
            dict(
                c.execute(
                    "SELECT control_id, status FROM control_log WHERE control_id = ANY(%s)", (ids,)
                ).fetchall()
            )
            if ids
            else {}
        )
    for d in out:  # what became of the orders sent from alerts ("Do it")
        act = (d["detail"] or {}).get("actioned")
        if act:
            act["order_status"] = status.get(act["control_id"], "sent")
            # done, given time to work, and the twin still sees the problem: back to you
            sent = datetime.fromisoformat(act["at"])
            act["stale"] = bool(
                act["order_status"] == "done"
                and not d["resolved_at"]
                and now - sent > STILL_THERE_AFTER
            )
    return out


STILL_THERE_AFTER = timedelta(days=2)


def _link_orders(c, out: list[dict]) -> None:
    """An open alert whose order was sent ('twin alert: <title>') since it was raised, but
    which isn't marked: mark it with the latest such order."""
    from psycopg.types.json import Jsonb

    for d in out:
        if d["resolved_at"] or (d["detail"] or {}).get("actioned"):
            continue
        row = c.execute(
            "SELECT control_id, params, created_at FROM control_log WHERE kind = 'order'"
            " AND note = %s AND created_at >= %s::timestamptz - interval '1 day'"
            " ORDER BY control_id DESC LIMIT 1",
            (f"twin alert: {d['title']}", d["raised_at"]),
        ).fetchone()
        if row:
            mark = {"control_id": row[0], "at": row[2].isoformat(), "order": row[1]}
            c.execute(
                "UPDATE twin_alerts SET detail = detail || %s WHERE id = %s",
                (Jsonb({"actioned": mark}), d["id"]),
            )
            d["detail"] = (d["detail"] or {}) | {"actioned": mark}


def stores(db_url: str, now: datetime) -> dict:
    from collections import defaultdict
    from zoneinfo import ZoneInfo

    from coffwe.twin.inventory import produce, requirements, stock

    day = now.astimezone(ZoneInfo("Asia/Kolkata")).date()
    with psycopg.connect(db_url) as c:
        items = stock(c, day)
        needs = requirements(c, day)
        lots = produce(c, day)
    for s in items:
        n = needs.get(s["code"])
        if n:
            s["next_need"] = {"on": n[0][0].isoformat(), "kg": round(sum(k for _, k, _ in n))}
    summary: dict = defaultdict(lambda: {"lots": 0, "fresh_kg": 0.0, "dry_kg": 0.0, "oldest": None})
    for lot in lots:
        key = (lot["product"], lot["stage"])
        s = summary[key]
        s["lots"] += 1
        s["fresh_kg"] += lot["fresh_kg"] or 0
        s["dry_kg"] += lot["dry_kg"] or 0
        since = lot["stage_since"]
        s["oldest"] = min(s["oldest"] or since, since) if since else s["oldest"]
    produce_rows = [
        {
            "product": p,
            "stage": st,
            "lots": v["lots"],
            "fresh_kg": round(v["fresh_kg"]),
            "dry_kg": round(v["dry_kg"]),
            "days_in_stage": (day - v["oldest"]).days if v["oldest"] else None,
        }
        for (p, st), v in sorted(summary.items())
    ]
    return {"day": day.isoformat(), "inputs": items, "produce": produce_rows}


def diagnosis_score(db_url: str, labels_dir, now: datetime, days: int = 30) -> dict:
    """The twin's sensor and station alerts against the live feed's answer key (every
    reading's true value and fault). Per fault: episodes, how many the twin caught and how
    fast; and alerts with no fault behind them."""
    from pathlib import Path

    import pandas as pd

    files = sorted(Path(labels_dir).glob("*.parquet"))[-days:]
    if not files:
        return {"available": False}
    lab = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    lab = lab[lab.measured_at <= now]
    with psycopg.connect(db_url) as c:
        got = c.execute(
            "SELECT entity, kind, raised_at, (detail->>'at')::timestamptz FROM twin_alerts"
            " WHERE category IN ('sensor', 'station') AND raised_at >= %s",
            (lab.measured_at.min(),),
        ).fetchall()
    al = pd.DataFrame(got, columns=["entity", "kind", "raised_at", "reading_at"])
    episodes = []

    def runs(frame, key_col, label, gap=timedelta(minutes=30), min_len=timedelta(0)):
        for key, g in frame.groupby(key_col):
            t = g.measured_at.sort_values()
            start = prev = t.iloc[0]
            for x in list(t.iloc[1:]) + [None]:
                if x is None or x - prev > gap:
                    if prev - start >= min_len:
                        episodes.append((label, key, start, prev))
                    start = x
                prev = x if x is not None else prev

    for fault in ("stuck", "drift", "clogged", "spike"):
        runs(lab[lab.fault == fault].assign(e="sensor:" + lab.sensor_code), "e", fault)
    from coffwe.feed.truth import all_sensors

    station_of = {x.code: x.station_code for x in all_sensors()}
    st = lab.assign(e="station:" + lab.sensor_code.map(station_of))
    runs(st[st.fate == "brownout"], "e", "brownout")
    runs(st[st.fate == "buffered"], "e", "radio", min_len=timedelta(hours=12))
    kinds = {
        "stuck": {"stuck"},
        "drift": {"drift"},
        "clogged": {"clogged"},
        "spike": {"spike"},
        "brownout": {"battery failing", "browned out"},
        "radio": {"radio fault"},
    }
    out, matched = {}, set()
    for label, entity, start, end in episodes:
        if label == "spike":  # a spike alert names the exact reading it caught
            near = (al.reading_at >= start - timedelta(minutes=1)) & (
                al.reading_at <= end + timedelta(minutes=1)
            )
        else:  # (late data is caught when it lands: allow for it)
            near = (al.raised_at >= start - timedelta(days=3)) & (
                al.raised_at <= end + timedelta(days=10)
            )
        hit = al[(al.entity == entity) & al.kind.isin(kinds[label]) & near]
        o = out.setdefault(label, {"episodes": 0, "caught": 0, "delays_h": []})
        o["episodes"] += 1
        if len(hit):
            o["caught"] += 1
            o["delays_h"].append(max(0.0, (hit.raised_at.min() - start).total_seconds() / 3600))
            matched |= set(hit.index)
    for o in out.values():
        d = o.pop("delays_h")
        o["median_delay_h"] = round(float(pd.Series(d).median()), 1) if d else None
    real = al[~al.kind.isin(["silent", "spike", "network outage"])]
    unmatched = [r for i, r in real.iterrows() if i not in matched]
    return {
        "available": True,
        "since": str(lab.measured_at.min()),
        "faults": out,
        "alerts_without_a_fault": len(unmatched),
        "network_outages": int((al.kind == "network outage").sum()),
    }


def act_on_alert(db_url: str, live, aid: int, order: dict | None = None) -> dict:
    """'Do it' on an alert: send its suggested order (or the one given) to the live estate
    and mark the alert actioned -- it leaves 'needs attention' and waits, as 'actioned',
    until the twin sees the problem fixed (then it resolves as usual)."""
    from psycopg.types.json import Jsonb

    with psycopg.connect(db_url) as c:
        row = c.execute(
            "SELECT detail, title, resolved_at FROM twin_alerts WHERE id = %s", (aid,)
        ).fetchone()
        if row is None:
            raise KeyError(f"no alert {aid}")
        detail, title, resolved = row
        if resolved is not None:
            raise ValueError("that alert is already resolved")
        done = detail.get("actioned")
        if done:  # acting again is only for a problem still there after its order was done
            st = c.execute(
                "SELECT status FROM control_log WHERE control_id = %s", (done["control_id"],)
            ).fetchone()
            sent = datetime.fromisoformat(done["at"])
            if not (st and st[0] == "done" and live.s.clock.now() - sent > STILL_THERE_AFTER):
                raise ValueError("that alert has already been actioned")
        order = order or detail.get("order")
        if not order:
            raise ValueError("that alert has no order to send")
        ctl = live.add_control("order", order, None, None, f"twin alert: {title}")
        mark = {
            "actioned": {
                "control_id": ctl["id"],
                "at": live.s.clock.now().isoformat(),
                "order": order,
            },
            "earlier_actions": (detail.get("earlier_actions") or []) + ([done] if done else []),
        }
        c.execute("UPDATE twin_alerts SET detail = detail || %s WHERE id = %s", (Jsonb(mark), aid))
    return {"alert": aid, "control": ctl}
