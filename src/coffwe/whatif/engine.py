"""What-if (Phase 4 M7): try a plan on copies of the estate before trying it for real.

A what-if copies the live estate and runs the copies forward -- once for "carry on as now"
and once for each plan you propose -- across ~20 plausible weathers, and compares what
happens: the harvest and what's lost, what it costs, the risks, and the money.

Two starting points, side by side:

  truth    an exact copy of the simulator: what would *really* follow (a real estate can
           never do this -- it's the answer key for the other)
  belief   the same copy, but with what the twin estimates -- each block's soil water, each
           unit's crop (ripe pool and berries to come), each hive's stores -- replaced by one
           of the twin's own ensemble members: the estate as the twin believes it to be. A
           real estate could run this one. Where the twin has no estimate (pests, the plants'
           health), the copy keeps the simulator's state.

The weathers: member k replays the weather of another year (seed) for the same calendar
dates -- climatology -- except that the coming week is nudged towards the twin's own
corrected forecast (M6), fading over the week. Every plan sees the *same* weathers and the
same chance events (a paired comparison), so a difference between plans is the plan's doing,
not luck.

The copies run without the people-level agents (their crews are planned the batch way),
which is ~20x faster; "carry on" runs the same way, so the comparison is fair.
"""

import pickle
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from coffwe.sim.estate import WeatherFeed

LIVE_CHECKPOINT = Path("data/live/estate.pkl")
TWIN_CHECKPOINT = Path("data/twin/twin.pkl")
MEMBER_SEED = 7000  # weather member k replays seed 7000 + k
NUDGE_DAYS = 7
STARTS = ("truth", "belief")


# --- prices (the money view) ----------------------------------------------------------------

# Defaults, in rupees: farm-gate and input prices typical of a Karnataka estate around 2026
# -- placeholders you can edit in the app (Manage -> What-if -> Prices).
PRICES: dict[str, tuple[str, str, float]] = {
    "coffee_arabica": ("Arabica parchment", "kg", 380.0),
    "coffee_robusta": ("Robusta cherry (dried)", "kg", 230.0),
    "pepper": ("Black pepper (dried)", "kg", 650.0),
    "areca": ("Areca nut (dried)", "kg", 450.0),
    "honey": ("Honey", "kg", 450.0),
    "milk": ("Milk", "L", 42.0),
    "wage": ("Labour", "worker-day", 550.0),
    "fertilizer": ("Fertilizer (average)", "kg", 28.0),
    "biocontrol": ("Sprays and biocontrol (average)", "kg", 450.0),
    # (Phase 6: the scorecard prices each spray material on its own -- the average charged the
    # lime in Bordeaux mixture at a biocontrol's price, ~20x too much)
    "copper_sulphate": ("Copper sulphate (Bordeaux)", "kg", 280.0),
    "lime": ("Hydrated lime (Bordeaux)", "kg", 20.0),
    "beauveria": ("Beauveria bassiana (formulated)", "kg", 450.0),
    "diesel": ("Diesel", "L", 92.0),
    "petrol": ("Petrol", "L", 102.0),
    "feed": ("Cattle and chicken feed", "kg", 32.0),
    "water": ("Pumping water", "m³", 6.0),
    "drone_day": ("Scouting drone, a flying day (pilot, batteries, upkeep)", "day", 2500.0),
    "rover_day": ("Scouting rover, a working day (upkeep, charging)", "day", 1200.0),
}
SCOUT_BUSHES_PER_DAY = 400  # a person scouting walks about this many bushes a day
OUTTURN = {"AR": 0.20, "RB": 0.42}  # dried kg per kg of cherry (washed / natural)
DRY_RATIO = {"pepper": 1 / 3, "areca": 0.35}


# --- the weathers ---------------------------------------------------------------------------


class MemberWeather:
    """Another year's weather for the same dates, nudged towards the twin's forecast for
    the coming week. Behaves like the estate's WeatherFeed (hour / frame_for)."""

    def __init__(self, k: int, start: date, fork_day: date, forecast: dict | None) -> None:
        self.feed = WeatherFeed(MEMBER_SEED + k, start)
        self.start, self.fork_day = start, fork_day
        self.rng = np.random.default_rng(MEMBER_SEED + k)
        # per day of the nudged week: (rain scale or added mm, temperature shift)
        self.nudge: dict[date, tuple[float, float, float]] = {}
        for lead in range(1, NUDGE_DAYS + 1):
            d = fork_day + timedelta(days=lead)
            f = (forecast or {}).get(d)
            if not f:
                continue
            w = 1 - (lead - 1) / NUDGE_DAYS  # trust in the forecast fades over the week
            hours = [self.feed.hour(d, h) for h in range(24)]
            member_rain = sum(x["rainfall"] for x in hours)
            member_tmax = max(x["air_temperature"] for x in hours)
            want = f.get("rain_mm")
            if want is None:
                scale, add = 1.0, 0.0
            else:
                target = w * want * float(self.rng.lognormal(0, 0.4)) + (1 - w) * member_rain
                scale = target / member_rain if member_rain > 0.2 else 0.0
                add = 0.0 if member_rain > 0.2 else target
            shift = w * ((f.get("tmax_c") or member_tmax) - member_tmax)
            self.nudge[d] = (scale, add, shift)

    def hour(self, day: date, h: int) -> dict[str, float]:
        wx = self.feed.hour(day, h)
        n = self.nudge.get(day)
        if n is None:
            return wx
        scale, add, shift = n
        wx = dict(wx)
        wx["rainfall"] = wx["rainfall"] * scale + (add / 4 if 14 <= h < 18 else 0.0)
        wx["air_temperature"] += shift
        return wx

    def frame_for(self, start: date, end: date):
        return self.feed.frame_for(start, end)


# --- the fork --------------------------------------------------------------------------------


def load_checkpoints(live: Path = LIVE_CHECKPOINT, twin: Path = TWIN_CHECKPOINT):
    """The live estate (truth) and the twin's state, as last saved."""
    state = pickle.loads(live.read_bytes())
    estate = getattr(state, "estate", state)
    tw = pickle.loads(twin.read_bytes()) if twin.exists() else None
    return estate, tw


def apply_belief(estate, tw, m: int) -> dict:
    """Overwrite what the twin estimates with its ensemble member m. Returns what changed."""
    changed = {"soil": 0, "crop": 0, "hives": 0}
    if tw is None:
        return changed
    soil, crop, live = tw.soil, tw.crop, getattr(tw, "livestock", None)
    th = soil.theta()
    codes = [b.code for b in estate.soil.blocks]
    from coffwe.twin.soilwater import BLOCKS as TB

    for i, b in enumerate(TB):
        if b.code in codes:
            j = codes.index(b.code)
            estate.soil.soil[j] = float(th[m % th.shape[0], i]) * float(estate.soil.depth_mm[j])
            changed["soil"] += 1
    if crop is not None and crop.day is not None:
        day = estate.day
        for u in estate.coffee.units:
            t = crop.units.get(u.code)
            if t is None:
                continue
            k = m % t.pool.shape[0]
            u.pool = np.array(t.pool[k], dtype=float).copy()
            # the berries still to ripen: this season's maturing cohorts -- or, before any are
            # maturing (the monsoon months), every cohort: the coming crop as the twin sees it
            mature = any(_maturing(c, day) for c in u.cohorts)
            pick = [c for c in u.cohorts if _maturing(c, day) or not mature]
            mine = sum(c.final_kg() * (1 - c.ripened_share) for c in pick)
            want = float(t.green(day, mature_only=mature)[k])
            if mine > 1:
                for c in pick:
                    c.potential_kg *= want / mine
            changed["crop"] += 1
    if live is not None and estate.bees is not None:
        for c in estate.bees.living():
            h = live.hives.get(c.hive_code)
            if h is not None and getattr(h, "stores", None) is not None:
                c.stores_kg = float(np.atleast_1d(h.stores)[m % len(np.atleast_1d(h.stores))])
                changed["hives"] += 1
    return changed


def _maturing(c, day: date) -> bool:
    from coffwe.sim.coffee import CURRENT_SEASON_MIN_AGE_DAYS

    return (day - c.opened_on).days >= CURRENT_SEASON_MIN_AGE_DAYS


# --- plans ------------------------------------------------------------------------------------


@dataclass
class PlanItem:
    """One change in a plan: any control the estate understands (policy, fertilizer_plan,
    order, or a nature control), starting `offset_days` after the fork, lasting `days`
    (None: to the horizon)."""

    kind: str
    params: dict
    offset_days: float = 0.0
    days: float | None = None


def apply_plan(estate, items: list[PlanItem]) -> None:
    t0 = estate.now
    for it in items:
        start = t0 + timedelta(days=it.offset_days)
        end = start + timedelta(days=it.days) if it.days else None
        estate.controls.add(it.kind, dict(it.params), start, end, t0, "what-if")


# --- what happens (the outcomes) ------------------------------------------------------------


@dataclass
class Marks:
    """Where each of the estate's logs stood at the fork, to measure only what follows."""

    day: date
    water_hours: int
    milk: int
    honey: int
    ledger: int
    irrigation: int


def mark(estate) -> Marks:
    e = estate
    return Marks(
        e.day,
        len(e.water_hours),
        len(e.cattle.milkings) if e.cattle else 0,
        len(e.bees.harvests) if e.bees else 0,
        len(e.harvest.ledger.movements),
        len(e.manager.log),
    )


def outcomes(estate, mk: Marks, prices: dict[str, float]) -> dict[str, float]:
    import pandas as pd

    e, d0 = estate, pd.Timestamp(mk.day)
    after = [r for r in e.coffee_rows if r["date"] >= d0]
    picked = [r for r in e.harvest_rows if r["date"] >= d0]
    out: dict[str, float] = {}
    for v, name in (("AR", "arabica"), ("RB", "robusta")):
        out[f"cherry_{name}_kg"] = sum(r["picked_kg"] for r in picked if r["variety"] == v)
    out["cherry_picked_kg"] = out["cherry_arabica_kg"] + out["cherry_robusta_kg"]
    out["cherry_fallen_kg"] = sum(r["fallen_kg"] for r in after)
    out["borer_loss_kg"] = sum(r.get("borer_loss_kg", 0) for r in after)
    out["overripe_picked_kg"] = sum(r["overripe_kg"] for r in picked)
    lots = [r for r in e.produce.rows() if r["day"] >= mk.day] if e.produce else []
    for p in ("pepper", "areca"):
        out[f"{p}_dry_kg"] = sum(r["fresh_kg"] for r in lots if r["product"] == p) * DRY_RATIO[p]
    out["honey_kg"] = sum(h["honey_kg"] for h in (e.bees.harvests[mk.honey :] if e.bees else []))
    out["milk_l"] = sum(x["litres"] for x in (e.cattle.milkings[mk.milk :] if e.cattle else []))
    # resources
    wh = e.water_hours[mk.water_hours :]
    out["water_pumped_m3"] = sum(h["irrigation_withdrawal_m3"] for h in wh)
    out["reservoir_end_m3"] = wh[-1]["reservoir_volume_m3"] if wh else float("nan")
    out["irrigation_mm"] = sum(float(x["mm"]) for x in e.manager.log[mk.irrigation :])
    used: dict[str, float] = {}
    for m in e.harvest.ledger.movements[mk.ledger :]:
        if m.reason == "used" and m.quantity < 0:
            used[m.item_code] = used.get(m.item_code, 0.0) - m.quantity
    cat = _categories()
    for group in ("fertilizer", "biocontrol", "feed"):
        out[f"{group}_kg"] = sum(q for k, q in used.items() if cat.get(k) == group)
    out["diesel_l"] = used.get("DIESEL", 0.0)
    out["petrol_l"] = sum(q for k, q in used.items() if k.startswith("PETROL"))
    out["labour_days"] = float(
        sum(1 for w in e.worker_rows if w["day"] >= mk.day and w["status"] == "at work")
    )
    # risks
    pests = [r for r in e.pests.daily if r["day"] >= mk.day]
    out["peak_rust"] = max((r["rust_incidence"] for r in pests), default=0.0)
    out["peak_borer"] = max((r["cbb_infestation"] for r in pests), default=0.0)
    out["machine_down_days"] = float(
        sum(1 for r in e.machines.daily if r["day"] >= mk.day and r["status"] == "faulty")
    )
    out["hive_low_days"] = float(
        sum(
            1
            for r in (e.bees.daily if e.bees else [])
            if r["day"] >= mk.day and r["stores_kg"] < 0.3
        )
    )
    out["stress_block_days"] = float(e._whatif_stress_days)  # counted as the copy ran
    # scouting (M8): its cost, and how many of the sick bushes the estate knows about
    people = [s for s in e.plants.scouting if s["day"] >= mk.day and s["observer"].startswith("W")]
    out["scouting_person_days"] = len(people) / SCOUT_BUSHES_PER_DAY
    days = getattr(e, "_whatif_device_days", {})
    out["drone_days"] = float(len(days.get("DRONE-01", ())))
    out["rover_days"] = float(len(days.get("ROVER-01", ())))
    out["sick_known_share"] = _sick_known(e)
    # money
    rev = (
        out["cherry_arabica_kg"] * OUTTURN["AR"] * prices["coffee_arabica"]
        + out["cherry_robusta_kg"] * OUTTURN["RB"] * prices["coffee_robusta"]
        + out["pepper_dry_kg"] * prices["pepper"]
        + out["areca_dry_kg"] * prices["areca"]
        + out["honey_kg"] * prices["honey"]
        + out["milk_l"] * prices["milk"]
    )
    cost = (
        out["drone_days"] * prices["drone_day"]
        + out["rover_days"] * prices["rover_day"]
        + out["labour_days"] * prices["wage"]
        + out["fertilizer_kg"] * prices["fertilizer"]
        + out["biocontrol_kg"] * prices["biocontrol"]
        + out["feed_kg"] * prices["feed"]
        + out["diesel_l"] * prices["diesel"]
        + out["petrol_l"] * prices["petrol"]
        + out["water_pumped_m3"] * prices["water"]
    )
    out["revenue_rs"], out["costs_rs"], out["profit_rs"] = rev, cost, rev - cost
    out["lost_crop_rs"] = (
        (out["cherry_fallen_kg"] + out["borer_loss_kg"]) * 0.3 * prices["coffee_robusta"]
    )
    return {k: float(v) for k, v in out.items()}


def _sick_known(e) -> float:
    """Of the coffee bushes truly at rust grade 2+ at the end, the share that someone (a
    person, the drone or the rover) graded 1+ in the last two weeks."""
    from coffwe.sim.scouting import rust_class

    p = e.plants
    sick = p.is_coffee & p.alive & (rust_class(p.rust) >= 2)
    if not sick.any():
        return float("nan")
    since = e.day - timedelta(days=14)
    seen = {s["tag"] for s in p.scouting if s["day"] >= since and (s.get("rust_class") or 0) >= 1}
    fleet = getattr(e, "fleet", None)
    if fleet is not None:
        seen |= {
            d["true_tag"]
            for d in fleet.detections
            if d["measured_at"].date() >= since and (d.get("rust_class") or 0) >= 1
        }
    return float(np.mean([t in seen for t in p.tag[sick]]))


def _categories() -> dict[str, str]:
    from coffwe.estate_data import INVENTORY_ITEMS

    return {i.code: i.category for i in INVENTORY_ITEMS}


# --- one run: a copy, a plan, a weather ------------------------------------------------------


_BASE: dict = {}  # (each worker gets the copies' starting point once)


def _init(base: bytes, twin: bytes | None) -> None:
    _BASE["estate"], _BASE["twin"] = base, twin


def _job(start, member, items, horizon_days, forecast, prices) -> dict:
    return run_one(
        _BASE["estate"], _BASE["twin"], start, member, items, horizon_days, forecast, prices
    )


def run_one(
    base: bytes,
    twin: bytes | None,
    start: str,
    member: int,
    items: list[PlanItem],
    horizon_days: int,
    forecast: dict | None,
    prices: dict[str, float],
) -> dict:
    estate = pickle.loads(base)
    estate.agents = None  # (crews planned the batch way: fast, and the same for every plan)
    if start == "belief":
        apply_belief(estate, pickle.loads(twin) if twin else None, member)
    estate.weather = MemberWeather(member, estate.start, estate.day, forecast)
    apply_plan(estate, items)
    mk = mark(estate)
    end = estate.now + timedelta(days=horizon_days)
    estate._whatif_stress_days = 0
    estate._whatif_device_days = {}
    seen = estate.day
    while estate.now < end:
        estate.step_hour()
        if estate.day != seen:  # a day finished: count the blocks that went thirsty
            seen = estate.day
            day_hours = estate.block_hours[-24:]
            if day_hours:
                ks = np.mean([h["water_stress"] for h in day_hours], axis=0)
                estate._whatif_stress_days += int((ks < 0.5).sum())
            fleet = getattr(estate, "fleet", None)
            if fleet is not None and fleet.detections:  # (keep two weeks: memory, not history)
                for d in fleet.detections[-6000:]:
                    worked = estate._whatif_device_days.setdefault(d["device"], set())
                    worked.add(d["measured_at"].date())
                cut = estate.now - timedelta(days=15)
                if fleet.detections[0]["measured_at"] < cut:
                    fleet.detections = [d for d in fleet.detections if d["measured_at"] >= cut]
    return outcomes(estate, mk, prices)


# --- the whole what-if ------------------------------------------------------------------------


def summarise(results: dict) -> dict:
    """results[(plan, start)] = list of outcome dicts, one per weather (same order for every
    plan). Per plan and start: median and 10-90% range of each outcome; and against "carry
    on", the median paired difference and how often the plan comes out ahead."""
    out: dict = {"plans": {}}
    keys = None
    for (plan, start), runs in results.items():
        keys = keys or list(runs[0])
        stats = {}
        for k in keys:
            v = np.array([r[k] for r in runs], float)
            stats[k] = {
                "median": float(np.nanmedian(v)),
                "p10": float(np.nanpercentile(v, 10)),
                "p90": float(np.nanpercentile(v, 90)),
            }
        out["plans"].setdefault(plan, {})[start] = stats
    for (plan, start), runs in results.items():
        base = results.get(("carry on", start))
        if plan == "carry on" or base is None:
            continue
        diff = {}
        for k in keys:
            d = np.array([a[k] - b[k] for a, b in zip(runs, base, strict=True)], float)
            diff[k] = {
                "median": float(np.nanmedian(d)),
                "p10": float(np.nanpercentile(d, 10)),
                "p90": float(np.nanpercentile(d, 90)),
                "ahead": float(np.mean(d > 0)),
            }
        out["plans"][plan][start]["vs_carry_on"] = diff
    return out


def run_whatif(
    plans: dict[str, list[PlanItem]],
    horizon_days: int,
    members: int = 20,
    starts=STARTS,
    prices: dict[str, float] | None = None,
    workers: int = 6,
    progress=None,
    live: Path = LIVE_CHECKPOINT,
    twin: Path = TWIN_CHECKPOINT,
    forecast: dict | None = None,
) -> dict:
    """Run every plan (plus "carry on") x start x weather; summarise."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    prices = {k: v[2] for k, v in PRICES.items()} | (prices or {})
    base, tw = load_checkpoints(live, twin)
    fork_at = base.now
    base_b = pickle.dumps(base, protocol=pickle.HIGHEST_PROTOCOL)
    tw_b = pickle.dumps(tw, protocol=pickle.HIGHEST_PROTOCOL) if tw is not None else None
    all_plans = {"carry on": []} | plans
    jobs = [(p, s, k) for p in all_plans for s in starts for k in range(members)]
    results: dict = {}
    done = 0
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(base_b, tw_b)) as pool:
        futs = {
            pool.submit(_job, s, k, all_plans[p], horizon_days, forecast, prices): (p, s, k)
            for p, s, k in jobs
        }
        for f in as_completed(futs):
            p, s, k = futs[f]
            results.setdefault((p, s), {})[k] = f.result()
            done += 1
            if progress:
                progress(done / len(jobs))
    ordered = {key: [v[k] for k in sorted(v)] for key, v in results.items()}
    out = summarise(ordered)
    out |= {
        "fork_at": fork_at.isoformat(),
        "horizon_days": horizon_days,
        "members": members,
        "starts": list(starts),
        "prices": prices,
        "season_end": season_end(fork_at.date()).isoformat(),
    }
    return out


def season_end(day: date) -> date:
    """The end of the coffee season the day is in (the harvest is in by the end of April)."""
    return date(day.year + (1 if day.month >= 5 else 0), 5, 1)


def horizon_for(choice: str, fork: datetime) -> int:
    if choice == "season":
        return max(30, (season_end(fork.date()) - fork.date()).days)
    return int(choice)


def twin_forecast(db_url: str, day: date) -> dict:
    """The twin's corrected weather forecast for the coming week (M6), by day."""
    import psycopg

    out: dict = {}
    with psycopg.connect(db_url) as c:
        made = c.execute(
            "SELECT max(made_on) FROM twin_forecasts WHERE model = 'weather_rain_mm'"
            " AND made_on <= %s",
            (day,),
        ).fetchone()[0]
        if made is None:
            return out
        for model, target, v in c.execute(
            "SELECT model, target_day, value FROM twin_forecasts WHERE made_on = %s"
            " AND model IN ('weather_rain_mm', 'weather_tmax')",
            (made,),
        ):
            out.setdefault(target, {})["rain_mm" if model == "weather_rain_mm" else "tmax_c"] = v
    return out
