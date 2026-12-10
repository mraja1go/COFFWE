"""Entity health, as of the estate's "today", in two views.

truth  the simulator's view: every plant's weekly snapshot (plus deaths and replantings
       since), every animal/hive/machine/worker's daily status. What the estate would
       know if it could see everything -- useful for you, and the yardstick for the twin.
known  what the estate has actually recorded: the latest scouting observation for each
       plant (rust grade, bored berries, dead / wilting / fruit rot), with its age;
       plants nobody has looked at yet are "unknown". Animals, hives, machines and
       workers are known from the estate's own records, so both views agree on them.

Everything is "as of" the estate clock (never past it): the database holds the whole
simulated season, but the twin may only see what has happened by now.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import psycopg

from coffwe.sim.plants import STATUS
from coffwe.twin import world as W

IST = ZoneInfo("Asia/Kolkata")
STATUSES = STATUS + ["unknown"]
CODE = {s: i for i, s in enumerate(STATUSES)}
BORED_FLAG = 3  # bored berries out of 30 that make a scout flag the bush
OPEN_SITES = {"PROC", "COWSHED", "NURSERY", "DRY"}  # open-sided: people work inside


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), tzinfo=IST)


def plants_truth(c: psycopg.Connection, day: date) -> dict[str, tuple[str, float]]:
    snap = c.execute(
        "SELECT max(time) FROM plant_state WHERE time <= %s", (_midnight(day),)
    ).fetchone()[0]
    out: dict[str, tuple[str, float]] = {}
    if snap is not None:
        for tag, status, health in c.execute(
            "SELECT tag, status, health FROM plant_state WHERE time = %s", (snap,)
        ):
            out[tag] = (status, health)
        since = snap.astimezone(IST).date()
    else:
        since = date.min
    # deaths and replantings since the snapshot
    for tag, event in c.execute(
        "SELECT tag, event FROM plant_events WHERE day > %s AND day <= %s ORDER BY day, id",
        (since, day),
    ):
        out[tag] = ("dead", 0.0) if event == "died" else ("young", 0.75)
    return out


def known_status(seen: str, rust_class: int | None, bored: int | None) -> tuple[str, float]:
    if seen == "dead":
        return "dead", 0.0
    if seen in ("quick wilt", "fruit rot", "stem borer"):
        return seen, 0.5
    if rust_class == 3:
        return "severe rust", 0.45
    if rust_class in (1, 2):
        return "rust", 0.8 if rust_class == 1 else 0.65
    if bored is not None and bored >= BORED_FLAG:
        return "borer", 0.75
    return "healthy", 0.95


def plants_known(c: psycopg.Connection, day: date) -> dict[str, tuple[str, float, int]]:
    out = {}
    for tag, obs_day, seen, rust_class, bored in c.execute(
        "SELECT DISTINCT ON (tag) tag, day, seen, rust_class, bored_of_30 FROM plant_observations"
        " WHERE day <= %s ORDER BY tag, day DESC, id DESC",
        (day,),
    ):
        status, health = known_status(seen, rust_class, bored)
        out[tag] = (status, health, (day - obs_day).days)
    # the estate's own work on a plant is known too: uprooted (a gap) or replanted (young)
    for tag, ev_day, event in c.execute(
        "SELECT DISTINCT ON (tag) tag, day, event FROM plant_events"
        " WHERE day <= %s AND event IN ('uprooted', 'replanted') ORDER BY tag, day DESC",
        (day,),
    ):
        seen = out.get(tag)
        if seen is None or (day - ev_day).days <= seen[2]:
            out[tag] = (
                ("gap", 0.0, (day - ev_day).days)
                if event == "uprooted"
                else ("young", 0.9, (day - ev_day).days)
            )
    return out


def others(c: psycopg.Connection, day: date) -> dict[str, dict]:
    rows = c.execute(
        "SELECT DISTINCT ON (entity) entity, time, status, health, detail FROM entity_state"
        " WHERE time <= %s AND time > %s ORDER BY entity, time DESC",
        (_midnight(day), _midnight(day - timedelta(days=3))),
    )
    return {e: {"status": s, "health": h, "detail": d} for e, _t, s, h, d in rows}


def worker_position(code: str, location: str, day: date) -> tuple[float, float] | None:
    """Where a worker stands today: somewhere in their block, or at their workplace."""
    from coffwe.twin.placement import _core_layout

    if location in ("away", ""):
        return None
    rng = np.random.default_rng([int(code[1:]), day.toordinal()])
    shapes = W.shapes()
    if location in shapes or location == "B10":
        poly = shapes["B10a" if location == "B10" else location]
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0)
        for _ in range(200):
            x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
            if W.point_in_polygon(np.array([x]), np.array([y]), poly)[0]:
                return float(x), float(y)
    layout = _core_layout()
    if location in layout:
        bx, by, w, d, _h, _ = layout[location]
        if location in OPEN_SITES:  # work happens under the roof / on the yard
            return float(bx + rng.uniform(-w / 3, w / 3)), float(by + rng.uniform(-d / 4, d / 4))
        return float(bx + rng.uniform(-w / 2, w / 2)), float(by - d / 2 - rng.uniform(2, 7))
    return None


def health_payload(db_url: str, day: date, view: str) -> dict:
    with psycopg.connect(db_url) as c:
        if view == "twin":  # M8c: the per-plant twin's belief, coffee only
            rows = c.execute(
                "SELECT tag, p_rust2, rust_class, borer, last_seen FROM twin_plants"
            ).fetchall()
            tags = [r[0] for r in rows]
            status = [
                CODE[
                    "severe rust"
                    if g >= 2.5
                    else "rust"
                    if p2 >= 0.5
                    else "borer"
                    if b >= 0.08
                    else "healthy"
                ]
                for _, p2, g, b, _ in rows
            ]
            health = [round(1 - 0.5 * p2, 2) for _, p2, _, _, _ in rows]
            age = [(day - s).days if s else None for *_, s in rows]
        elif view == "known":
            known = plants_known(c, day)
            tags = list(known)
            status = [CODE[known[t][0]] for t in tags]
            health = [round(known[t][1], 2) for t in tags]
            age = [known[t][2] for t in tags]
        else:
            truth = plants_truth(c, day)
            tags = list(truth)
            status = [CODE[truth[t][0]] for t in tags]
            health = [round(float(truth[t][1]), 2) for t in tags]
            age = None
        ent = others(c, day)
    workers = {}
    for key, s in ent.items():
        if key.startswith("worker:"):
            loc = s["detail"].get("location", "")
            pos = worker_position(key.split(":")[1], loc, day)
            if pos:
                z = float(W.elevation(np.array([pos[0]]), np.array([pos[1]]))[0])
                workers[key] = {
                    "x": round(pos[0], 1),
                    "y": round(pos[1], 1),
                    "z": round(z, 2),
                    "area": loc,
                }
            else:
                workers[key] = None  # not on the estate today
    return {
        "day": day.isoformat(),
        "view": view,
        "statuses": STATUSES,
        "plants": {"tags": tags, "status": status, "health": health, "obs_age_days": age},
        "entities": ent,
        "workers": workers,
    }


def entity_health(db_url: str, key: str, day: date) -> dict:
    """One entity's health now and its history up to today (both views for a plant)."""
    kind, code = key.split(":", 1)
    out: dict = {}
    with psycopg.connect(db_url) as c:
        if kind == "plant":
            hist = c.execute(
                "SELECT time, status, health, rust, defoliation, borer, cherry_kg, age_years"
                " FROM plant_state WHERE tag = %s AND time <= %s ORDER BY time",
                (code, _midnight(day)),
            ).fetchall()
            out["history"] = [
                {
                    "t": t.astimezone(IST).date().isoformat(),
                    "status": s,
                    "health": h,
                    "rust": r,
                    "defoliation": d,
                    "borer": b,
                    "cherry_kg": ck,
                    "age_years": a,
                }
                for t, s, h, r, d, b, ck, a in hist
            ]
            truth = plants_truth_one(c, code, day, hist[-1] if hist else None)
            out["truth"] = truth
            out["events"] = [
                {"day": d.isoformat(), "event": e, "cause": cause}
                for d, e, cause in c.execute(
                    "SELECT day, event, cause FROM plant_events WHERE tag = %s AND day <= %s"
                    " ORDER BY day",
                    (code, day),
                )
            ]
            obs = c.execute(
                "SELECT day, observer, seen, rust_class, bored_of_30 FROM plant_observations"
                " WHERE tag = %s AND day <= %s ORDER BY day DESC, id DESC LIMIT 12",
                (code, day),
            ).fetchall()
            out["observations"] = [
                {"day": d.isoformat(), "observer": o, "seen": s, "rust_class": rc, "bored_of_30": b}
                for d, o, s, rc, b in obs
            ]
            work = [e for e in reversed(out["events"]) if e["event"] in ("uprooted", "replanted")]
            if work and (not obs or work[0]["day"] >= obs[0][0].isoformat()):
                # the estate's own record of digging it out or planting it is the latest news
                w0 = date.fromisoformat(work[0]["day"])
                out["known"] = {
                    "status": "gap" if work[0]["event"] == "uprooted" else "young",
                    "health": 0.0 if work[0]["event"] == "uprooted" else 0.9,
                    "observed_on": work[0]["day"],
                    "days_ago": (day - w0).days,
                }
            elif obs:
                d0, _o, s0, rc0, b0 = obs[0]
                st, h = known_status(s0, rc0, b0)
                out["known"] = {
                    "status": st,
                    "health": h,
                    "observed_on": d0.isoformat(),
                    "days_ago": (day - d0).days,
                }
            else:
                out["known"] = {"status": "unknown", "health": None}
            tw = c.execute(
                "SELECT rust_class, p_rust2, rust_sure, borer, borer_sd, last_seen, seen_by,"
                " updated_on FROM twin_plants WHERE tag = %s",
                (code,),
            ).fetchone()
            if tw:  # M8c: the per-plant twin
                out["twin"] = dict(
                    zip(
                        (
                            "rust_grade",
                            "p_rust2",
                            "sure",
                            "borer",
                            "borer_sd",
                            "last_seen",
                            "seen_by",
                            "as_of",
                        ),
                        tw,
                        strict=True,
                    )
                )
        else:
            hist = c.execute(
                "SELECT time, status, health, detail FROM entity_state WHERE entity = %s"
                " AND time <= %s AND time > %s ORDER BY time",
                (key, _midnight(day), _midnight(day - timedelta(days=180))),
            ).fetchall()
            out["history"] = [
                {"t": t.astimezone(IST).date().isoformat(), "status": s, "health": h}
                for t, s, h, _d in hist
            ]
            if hist:
                _t, s, h, detail = hist[-1]
                out["truth"] = out["known"] = {"status": s, "health": h, "detail": detail}
    return out


def plants_truth_one(c, tag: str, day: date, last) -> dict | None:
    if last is None:
        return None
    t, s, h, r, d, b, ck, a = last
    since = t.astimezone(IST).date()
    ev = c.execute(
        "SELECT event, day FROM plant_events WHERE tag = %s AND day > %s AND day <= %s"
        " ORDER BY day DESC, id DESC LIMIT 1",
        (tag, since, day),
    ).fetchone()
    if ev:
        s, h = ("dead", 0.0) if ev[0] == "died" else ("young", 0.75)
    return {
        "status": s,
        "health": h,
        "rust": r,
        "defoliation": d,
        "borer": b,
        "cherry_kg": ck,
        "age_years": a,
        "as_of_snapshot": since.isoformat(),
    }


def area_counts(db_url: str, block: str, day: date) -> dict:
    """Plant status counts in a block, in both views."""
    with psycopg.connect(db_url) as c:
        truth = plants_truth(c, day)
        known = plants_known(c, day)
    prefix = f"{block}-"
    t_counts: dict[str, int] = {}
    for tag, (s, _h) in truth.items():
        if tag.startswith(prefix):
            t_counts[s] = t_counts.get(s, 0) + 1
    k_counts: dict[str, int] = {}
    total = sum(t_counts.values())
    seen = 0
    for tag, (s, _h, _age) in known.items():
        if tag.startswith(prefix):
            k_counts[s] = k_counts.get(s, 0) + 1
            seen += 1
    k_counts["unknown"] = total - seen
    return {"truth": t_counts, "known": k_counts}
