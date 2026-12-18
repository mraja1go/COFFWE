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


# --- M6: forecasts and the scoreboard ------------------------------------------------------------


def forecasts(db_url: str, now: datetime) -> dict:
    """Tonight's forecasts (the latest night the twin ran its models), by model; and the
    learned fault detector's second opinions from the last two days."""
    from zoneinfo import ZoneInfo

    day = now.astimezone(ZoneInfo("Asia/Kolkata")).date()
    with psycopg.connect(db_url) as c:
        made = c.execute(
            "SELECT max(made_on) FROM twin_forecasts WHERE made_on <= %s"
            " AND model <> 'fault_second_opinion'",
            (day,),
        ).fetchone()[0]
        rows = (
            c.execute(
                "SELECT model, entity, target_day, value, lo, hi, detail FROM twin_forecasts"
                " WHERE made_on = %s AND model <> 'fault_second_opinion'"
                " ORDER BY model, entity, target_day",
                (made,),
            ).fetchall()
            if made
            else []
        )
        notes = c.execute(
            "SELECT entity, made_on, value, detail FROM twin_forecasts"
            " WHERE model = 'fault_second_opinion' AND made_on > %s ORDER BY made_on DESC, id DESC",
            (day - timedelta(days=2),),
        ).fetchall()
    out: dict = {}
    for model, entity, target, v, lo, hi, detail in rows:
        out.setdefault(model, []).append(
            {
                "entity": entity,
                "target_day": target.isoformat(),
                "value": v,
                "lo": lo,
                "hi": hi,
                "detail": detail or {},
            }
        )
    return {
        "made_on": made.isoformat() if made else None,
        "models": out,
        "second_opinion": [
            {"sensor": e.split(":", 1)[1], "on": d.isoformat(), "p": v} | (det or {})
            for e, d, v, det in notes
        ],
    }


def _brier(p, y) -> float | None:
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2)) if len(p) else None


def _mae(a, b) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.mean(np.abs(a[ok] - b[ok]))) if ok.any() else None


# (named apart from SCORED above: one name for both silently broke the twin score in M6b)
FORECAST_SCORED = {  # model -> (what it forecasts, unit or "probability")
    "weather_tmax": ("Max temperature", "°C"),
    "weather_tmin": ("Min temperature", "°C"),
    "weather_rain_mm": ("Rain", "mm"),
    "weather_wet_day": ("Chance of rain", "probability"),
    "soil_moisture": ("Soil water", "m³/m³"),
    "rust_risk": ("Rust crossing 15%", "probability"),
    "borer_risk": ("Borer crossing 5%", "probability"),
    "picking_load": ("Cherry ripening (a week)", "kg"),
    "machine_failure": ("Machine breakdown (30 days)", "probability"),
    "milk_week": ("Milk (a week, per cow)", "L/day"),
    "hive_stores": ("Hive stores (2 weeks)", "kg"),
    "yield_oct": ("Season yield", "kg"),
    "yield_jun": ("Season yield", "kg"),
}


def forecast_score(db_url: str, now: datetime, days: int = 90) -> dict:
    """The scoreboard: every forecast whose day has come, graded twice -- against the
    simulator's answer key (the truth) and against the estate's own records (what a real
    estate could check). For weather, the district forecast is graded beside it."""
    from zoneinfo import ZoneInfo

    import pandas as pd

    day = now.astimezone(ZoneInfo("Asia/Kolkata")).date()
    since = day - timedelta(days=days)
    with psycopg.connect(db_url) as c:
        f = pd.DataFrame(
            c.execute(
                "SELECT made_on, model, entity, target_day, value, detail FROM twin_forecasts"
                " WHERE target_day < %s AND made_on >= %s AND model <> 'fault_second_opinion'",
                (day, since),
            ).fetchall(),
            columns=["made_on", "model", "entity", "target_day", "value", "detail"],
        )
        if f.empty:
            return {"as_of": day.isoformat(), "models": []}
        key = pd.DataFrame(
            c.execute(
                "SELECT day, entity, attr, value FROM answer_key_daily"
                " WHERE day >= %s AND day < %s",
                (since, day),
            ).fetchall(),
            columns=["day", "entity", "attr", "value"],
        )
        reg = pd.DataFrame(
            c.execute(
                "SELECT day, rain_mm, tmax_c, tmin_c FROM weather_register WHERE day >= %s",
                (since,),
            ).fetchall(),
            columns=["day", "rain_mm", "tmax_c", "tmin_c"],
        ).set_index("day")
        probe = (
            pd.DataFrame(
                c.execute(
                    "SELECT (r.measured_at AT TIME ZONE 'Asia/Kolkata')::date,"
                    " split_part(s.code, '-', 2), avg(r.value) FROM sensor_readings r"
                    " JOIN sensors s ON s.id = r.sensor_id"
                    " WHERE s.code LIKE 'FS-%%-soil_moisture' AND r.measured_at >= %s"
                    " GROUP BY 1, 2",
                    (
                        datetime.combine(
                            since, datetime.min.time(), tzinfo=ZoneInfo("Asia/Kolkata")
                        ),
                    ),
                ).fetchall(),
                columns=["day", "block", "v"],
            )
            .set_index(["day", "block"])
            .v
        )
        picked = pd.DataFrame(
            c.execute(
                "SELECT t.picked_on, b.code || '-' || t.variety, sum(t.picked_kg)"
                " FROM picking_register t JOIN blocks b ON b.id = t.block_id"
                " WHERE t.picked_on >= %s GROUP BY 1, 2",
                (since,),
            ).fetchall(),
            columns=["day", "unit", "kg"],
        )
        milk = (
            pd.DataFrame(
                c.execute(
                    "SELECT ca.code, m.milked_on, sum(m.litres)::float FROM milkings m"
                    " JOIN cattle ca ON ca.id = m.cattle_id WHERE m.milked_on >= %s GROUP BY 1, 2",
                    (since,),
                ).fetchall(),
                columns=["cow", "day", "l"],
            )
            .set_index(["cow", "day"])
            .l
        )
        insp = pd.DataFrame(
            c.execute(
                "SELECT h.code, i.inspected_on, i.stores_kg FROM hive_inspections i JOIN hives h"
                " ON h.id = i.hive_id WHERE i.inspected_on >= %s",
                (since,),
            ).fetchall(),
            columns=["hive", "day", "kg"],
        )
        fails = pd.DataFrame(
            c.execute(
                "SELECT a.code, e.occurred_on FROM asset_events e"
                " JOIN assets a ON a.id = e.asset_id"
                " WHERE e.event_type = 'failure' AND e.occurred_on >= %s",
                (since,),
            ).fetchall(),
            columns=["asset", "day"],
        )
        scout = pd.DataFrame(
            c.execute(
                "SELECT day, split_part(tag, '-', 1) || '-' || split_part(tag, '-', 2),"
                " avg((rust_class >= 2)::int)::float, avg(bored_of_30 / 30.0)::float"
                " FROM plant_observations WHERE day >= %s AND source IN ('person', 'rover')"
                " GROUP BY 1, 2 ORDER BY 1",
                (since,),
            ).fetchall(),
            columns=["day", "unit", "rust", "bored"],
        )
    truth = key.set_index(["entity", "attr", "day"]).value.sort_index()

    def t(entity, attr, d):
        try:
            return float(truth.loc[(entity, attr, d)])
        except KeyError:
            return np.nan

    out = []
    for model, g in f.groupby("model"):
        if model not in FORECAST_SCORED:
            continue
        name, unit = FORECAST_SCORED[model]
        prob = unit == "probability"
        yt, yr = [], []
        district = []
        for x in g.itertuples():
            e, td, d0 = x.entity, x.target_day, x.made_on
            if model.startswith("weather_"):
                attr = {"weather_tmax": "tmax_c", "weather_tmin": "tmin_c"}.get(model, "rain_mm")
                tv = t("estate", attr, td)
                rv = reg[attr].get(td, np.nan) if attr in reg else np.nan
                if model == "weather_wet_day":
                    tv, rv = (
                        float(tv >= 1) if tv == tv else np.nan,
                        float(rv >= 1) if rv == rv else np.nan,
                    )
                    district.append((x.detail.get("district", {}).get("rain_chance"), tv))
                else:
                    district.append((x.detail.get("district", {}).get(attr), tv))
            elif model == "soil_moisture":
                tv, rv = t(e, "soil_moisture", td), probe.get((td, e.split(":")[1]), np.nan)
            elif model in ("rust_risk", "borer_risk"):
                attr, thr, col = (
                    ("rust_incidence", 0.15, "rust")
                    if model == "rust_risk"
                    else ("cbb_infestation", 0.05, "bored")
                )
                win = [d0 + timedelta(days=k) for k in range(1, 29)]
                vals = [t(e, attr, d) for d in win]
                tv = float(np.nanmax(vals) >= thr) if not all(np.isnan(vals)) else np.nan
                sc = scout[(scout.unit == e.split(":")[1]) & scout.day.isin(win)][col]
                rv = float(sc.max() >= thr) if len(sc) else np.nan
                # The models answer "will a block still below the threshold cross it?" (that's
                # what they were trained on). A block already above has nothing to forecast:
                # grading it scored "1% chance" against a certain "yes" (M9 found rust's Brier
                # 0.30 was all such cases; on the real question it was 0.000).
                if t(e, attr, d0) >= thr:
                    tv = np.nan
                before = scout[(scout.unit == e.split(":")[1]) & (scout.day <= d0)][col]
                if len(before) and before.iloc[-1] >= thr:
                    rv = np.nan
            elif model == "picking_load":
                win = [td - timedelta(days=k) for k in range(7)]
                vals = [t(e, "ripened_kg", d) for d in win]
                tv = float(np.nansum(vals)) if not all(np.isnan(vals)) else np.nan
                u = e.split(":")[1]
                rv = float(picked[(picked.unit == u) & picked.day.isin(win)].kg.sum())
            elif model == "machine_failure":
                win = [d0 + timedelta(days=k) for k in range(1, 31)]
                vals = [t(e, "faulty", d) for d in win]
                tv = float(np.nanmax(vals) >= 1) if not all(np.isnan(vals)) else np.nan
                a = e.split(":")[1]
                rv = float(((fails.asset == a) & fails.day.isin(win)).any())
            elif model == "milk_week":
                cow = e.split(":")[1]
                vals = [milk.get((cow, d0 + timedelta(days=k)), np.nan) for k in range(1, 8)]
                tv = rv = float(np.mean(vals)) if not any(np.isnan(vals)) else np.nan
            elif model == "hive_stores":
                tv = t(e, "stores_kg", td)
                near = insp.day.map(lambda d, td=td: abs((d - td).days) <= 3)
                h = insp[(insp.hive == e.split(":")[1]) & near]
                rv = float(h.kg.iloc[0]) if len(h) else np.nan
            elif model.startswith("yield"):
                u = e.split(":")[1]
                tv = np.nan  # (graded at the season's end, from the picking register)
                rv = float(picked[picked.unit == u].kg.sum()) if td < day else np.nan
            else:
                continue
            yt.append((x.value, tv))
            yr.append((x.value, rv))
        a, b = np.array(yt, float), np.array(yr, float)
        if not len(a):
            continue
        ok_t, ok_r = ~np.isnan(a[:, 1]), ~np.isnan(b[:, 1])
        metric = _brier if prob else _mae
        row = {
            "model": model,
            "name": name,
            "unit": unit,
            "metric": "Brier" if prob else "MAE",
            "graded_truth": int(ok_t.sum()),
            "graded_records": int(ok_r.sum()),
            "vs_truth": metric(a[ok_t, 0], a[ok_t, 1]) if ok_t.any() else None,
            "vs_records": metric(b[ok_r, 0], b[ok_r, 1]) if ok_r.any() else None,
        }
        if district:
            d = np.array([(np.nan if p is None else p, y) for p, y in district], float)
            ok = ~np.isnan(d).any(axis=1)
            row["district_vs_truth"] = metric(d[ok, 0], d[ok, 1]) if ok.any() else None
        if prob and ok_t.any():
            row["events_truth"] = int(a[ok_t, 1].sum())
        out.append(row)
    return {"as_of": day.isoformat(), "days": days, "models": out}


# --- M8: machine scouting --------------------------------------------------------------------


def scouting_score(db_url: str, now: datetime, days: int = 30) -> dict:
    """Machine scouting graded against the answer key (scout_labels): each machine's view,
    what the processing made of it, and the per-plant twin against each bush's truth --
    beside what the people's scouting alone would know."""
    from zoneinfo import ZoneInfo

    from coffwe.sim.scouting import RUST_CLASS_EDGES

    ist = ZoneInfo("Asia/Kolkata")
    since = now - timedelta(days=days)
    e1, e2, e3 = RUST_CLASS_EDGES
    grade = (
        f"(CASE WHEN l.rust >= {e3} THEN 3 WHEN l.rust >= {e2} THEN 2"
        f" WHEN l.rust >= {e1} THEN 1 ELSE 0 END)"
    )
    live_ok = "l.alive AND NOT d.dead"
    flagged = "(coalesce(d.rust_class, 0) >= 1)::int"
    out: dict = {"days": days, "devices": [], "processing": {}, "plants": None}
    with psycopg.connect(db_url) as c:
        for kind, n, match, exact, caught, false, borer_r in c.execute(
            "SELECT d.kind, count(*),"
            " avg((d.matched_tag = l.tag)::int) FILTER (WHERE d.matched_tag IS NOT NULL),"
            f" avg((d.rust_class = {grade})::int)"
            "  FILTER (WHERE d.rust_class IS NOT NULL AND l.alive),"
            f" avg({flagged}) FILTER (WHERE {grade} >= 2 AND {live_ok}),"
            f" avg({flagged}) FILTER (WHERE {grade} = 0 AND {live_ok}),"
            " corr(d.bored_of_30 / 30.0, l.borer)"
            " FROM plant_detections d JOIN scout_labels l USING (device, seq)"
            " WHERE d.measured_at > %s GROUP BY 1 ORDER BY 1",
            (since,),
        ):
            out["devices"].append(
                {
                    "kind": kind,
                    "detections": n,
                    "matched_right": match,
                    "grade_exact": exact,
                    "sick_caught": caught,
                    "false_alarms": false,
                    "borer_corr": borer_r,
                }
            )
        out["processing"] = {
            f"{k}:{s}": n
            for k, s, n in c.execute(
                "SELECT kind, coalesce(status, 'waiting'), count(*) FROM plant_detections"
                " WHERE measured_at > %s GROUP BY 1, 2",
                (since,),
            )
        }
        tm = c.execute("SELECT max(time) FROM plant_state WHERE time <= %s", (now,)).fetchone()[0]
        if tm is None:
            return out
        rows = c.execute(
            f"SELECT {grade.replace('l.rust', 's.rust')}, t.p_rust2, t.rust_class, s.borer,"
            " t.borer,"
            " (SELECT o.rust_class FROM plant_observations o WHERE o.tag = s.tag"
            "  AND o.source = 'person' AND o.rust_class IS NOT NULL AND o.day > %s"
            "  ORDER BY o.day DESC LIMIT 1)"
            " FROM plant_state s JOIN twin_plants t USING (tag)"
            " WHERE s.time = %s AND s.status <> 'dead'",
            ((tm.astimezone(ist) - timedelta(days=14)).date(), tm),
        ).fetchall()
    if not rows:
        return out
    a = np.array(
        [[r[0], r[1], r[2], r[3], r[4], -1 if r[5] is None else r[5]] for r in rows], float
    )
    sick = a[:, 0] >= 2
    out["plants"] = {
        "as_of": tm.astimezone(ist).date().isoformat(),
        "bushes": len(a),
        "sick": int(sick.sum()),
        "twin_found": float(np.mean(a[sick, 1] >= 0.5)) if sick.any() else None,
        "twin_false": float(np.mean(a[~sick, 1] >= 0.5)) if (~sick).any() else None,
        "twin_grade_mae": float(np.mean(np.abs(a[:, 2] - a[:, 0]))),
        "twin_borer_mae": float(np.mean(np.abs(a[:, 4] - a[:, 3]))),
        # what people's scouting alone knows: a recent person's grade of 2+, bush by bush
        "people_found": float(np.mean(a[sick, 5] >= 2)) if sick.any() else None,
        "people_seen": float(np.mean(a[:, 5] >= 0)),
    }
    return out
