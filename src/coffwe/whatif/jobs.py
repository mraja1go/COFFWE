"""What-if runs as jobs (M7): start one on a fresh snapshot of the live estate, follow its
progress, read its results, apply the plan you like; and the price list for the money view."""

import json
import threading
import traceback
from datetime import timedelta

import psycopg

from coffwe.whatif.engine import PRICES, PlanItem, horizon_for, run_whatif, twin_forecast

ALLOWED = {
    "policy",
    "fertilizer_plan",
    "order",
    "scenario",
    "weather_sliders",
    "climate_shift",
    "weather_plan",
    "outbreak",
    "fertilizer_scale",
}
NATURE = {"scenario", "weather_sliders", "climate_shift", "weather_plan", "outbreak"}
MAX_PLANS, MAX_MEMBERS = 3, 30
_running = threading.Lock()


# --- prices -----------------------------------------------------------------------------------


def prices(db_url: str) -> list[dict]:
    with psycopg.connect(db_url) as c:
        saved = dict(c.execute("SELECT code, rupees FROM price_list").fetchall())
    return [
        {"code": k, "label": lab, "unit": unit, "default": d, "rupees": saved.get(k, d)}
        for k, (lab, unit, d) in PRICES.items()
    ]


def set_prices(db_url: str, values: dict) -> list[dict]:
    rows = []
    for k, v in values.items():
        if k not in PRICES:
            raise ValueError(f"unknown price {k!r}")
        v = float(v)
        if not 0 <= v < 1e6:
            raise ValueError(f"{k}: price out of range")
        rows.append((k, v))
    with psycopg.connect(db_url) as c:
        c.executemany(
            "INSERT INTO price_list (code, rupees) VALUES (%s, %s)"
            " ON CONFLICT (code) DO UPDATE SET rupees = EXCLUDED.rupees",
            rows,
        )
        c.commit()
    return prices(db_url)


# --- plans ------------------------------------------------------------------------------------


def normalise(live, plans: dict) -> dict[str, list[PlanItem]]:
    """Check each plan's changes by the live estate's own rules; turn a fertilizer scale
    into a fertilizer plan (today's calendar, doses x the factor)."""
    from coffwe.live.service import validate_control

    if not plans:
        raise ValueError("add at least one plan to compare with carrying on")
    if len(plans) > MAX_PLANS:
        raise ValueError(f"at most {MAX_PLANS} plans at a time")
    e = live.s.estate
    out = {}
    for name, items in plans.items():
        name = str(name).strip()[:40] or "plan"
        if name == "carry on":
            raise ValueError('"carry on" is the comparison itself: name your plan something else')
        clean = []
        for it in items:
            kind, params = it.get("kind"), dict(it.get("params") or {})
            if kind not in ALLOWED:
                raise ValueError(f"{name}: can't try {kind!r} in a what-if")
            if kind == "fertilizer_scale":
                f = float(params.get("factor", 1.0))
                if not 0 <= f <= 3:
                    raise ValueError(f"{name}: fertilizer factor should be between 0 and 3")
                kind = "fertilizer_plan"
                params = {
                    "entries": [
                        x | {"kg_per_ha": round(x["kg_per_ha"] * f, 1)} for x in e.calendar()
                    ]
                }
            offset = float(it.get("offset_days") or 0)
            days = float(it["days"]) if it.get("days") else None
            start = e.now + timedelta(days=offset)
            params, end = validate_control(
                kind, params, start, start + timedelta(days=days) if days else None
            )
            clean.append(
                PlanItem(
                    kind, params, offset, (end - start).total_seconds() / 86400 if end else None
                )
            )
        if not clean:
            raise ValueError(f"{name}: the plan has no changes")
        out[name] = clean
    return out


# --- runs -------------------------------------------------------------------------------------


def start(db_url: str, live, spec: dict) -> int:
    """Validate, snapshot the live estate, and run the what-if in the background."""
    if not _running.acquire(blocking=False):
        raise ValueError("a what-if is already running: wait for it to finish")
    try:
        plans = normalise(live, spec.get("plans") or {})
        members = max(4, min(int(spec.get("members") or 20), MAX_MEMBERS))
        starts = [
            s for s in (spec.get("starts") or ["truth", "belief"]) if s in ("truth", "belief")
        ]
        with live.lock:
            live.save()  # (the copies start from the estate as it is now)
            now = live.s.estate.now
        horizon = horizon_for(str(spec.get("horizon") or "90"), now)
        stored = {
            "plans": {n: [vars(i) for i in items] for n, items in plans.items()},
            "horizon": spec.get("horizon") or "90",
            "horizon_days": horizon,
            "members": members,
            "starts": starts,
            "notes": spec.get("notes", ""),
        }
        with psycopg.connect(db_url) as c:
            rid = c.execute(
                "INSERT INTO whatif_runs (created_at, spec, status, progress) VALUES"
                " (%s, %s, 'running', 0) RETURNING id",
                (now, json.dumps(stored, default=str)),
            ).fetchone()[0]
            c.commit()
        price = {p["code"]: p["rupees"] for p in prices(db_url)}
        fc = twin_forecast(db_url, now.date())
    except Exception:
        _running.release()
        raise

    def work():
        last = [0.0]

        def progress(f):
            if f - last[0] >= 0.02 or f >= 1:
                last[0] = f
                with psycopg.connect(db_url) as c:
                    c.execute("UPDATE whatif_runs SET progress = %s WHERE id = %s", (f, rid))
                    c.commit()

        try:
            res = run_whatif(plans, horizon, members, starts, price, progress=progress, forecast=fc)
            status, err = "done", None
        except Exception as e:  # (shown in the app)
            res, status, err = (
                None,
                "failed",
                f"{type(e).__name__}: {e}\n{traceback.format_exc()[-800:]}",
            )
        finally:
            _running.release()
        with psycopg.connect(db_url) as c:
            c.execute(
                "UPDATE whatif_runs SET status = %s, result = %s, error = %s, progress = 1"
                " WHERE id = %s",
                (status, json.dumps(res, default=str) if res else None, err, rid),
            )
            c.commit()

    threading.Thread(target=work, name=f"whatif-{rid}", daemon=True).start()
    return rid


def runs(db_url: str, limit: int = 20) -> list[dict]:
    with psycopg.connect(db_url) as c:
        rows = c.execute(
            "SELECT id, created_at, spec, status, progress, error FROM whatif_runs"
            " ORDER BY id DESC LIMIT %s",
            (limit,),
        ).fetchall()
    return [
        {"id": i, "created_at": t.isoformat(), "spec": s, "status": st, "progress": p, "error": e}
        for i, t, s, st, p, e in rows
    ]


def get(db_url: str, rid: int) -> dict | None:
    with psycopg.connect(db_url) as c:
        r = c.execute(
            "SELECT id, created_at, spec, status, progress, result, error FROM whatif_runs"
            " WHERE id = %s",
            (rid,),
        ).fetchone()
    if r is None:
        return None
    i, t, s, st, p, res, e = r
    return {
        "id": i,
        "created_at": t.isoformat(),
        "spec": s,
        "status": st,
        "progress": p,
        "result": res,
        "error": e,
    }


def apply(db_url: str, live, rid: int, plan: str) -> list[dict]:
    """Put a plan's changes on the live estate (not its nature scenarios: those were only a
    test of the plan)."""
    run = get(db_url, rid)
    if run is None or plan not in run["spec"]["plans"]:
        raise ValueError("no such plan")
    out = []
    for it in run["spec"]["plans"][plan]:
        if it["kind"] in NATURE:
            continue
        with live.lock:
            now = live.s.estate.now
        out.append(
            live.add_control(
                it["kind"],
                it["params"],
                now + timedelta(days=it["offset_days"]),
                it.get("days"),
                f"what-if #{rid}: {plan}",
            )
        )
    if not out:
        raise ValueError("this plan only changes the weather or pests: there's nothing to apply")
    return out
