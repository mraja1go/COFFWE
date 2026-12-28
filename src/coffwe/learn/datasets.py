# ruff: noqa: E501
"""Phase 6 M2: datasets from the factory's seasons (data/learn/<task>.parquet).

Each row is what the estate knew on one evening, and -- from the simulator's answer key --
what was really so. Inputs come only from what a real estate could know (its records, the
twin's estimates, the sensors' weather); the answer key is used only for the label.

  borer   one row per coffee unit (block-variety) per day: the berry borer's true share of
          berries bored that day (the nowcast's label), and in 7 days.
  machine one row per working machine per day: the machine log, and whether it broke down
          within 30 days (the breakdown model's label).
  hive    one row per hive per day: the twin's estimate and its trend, weather, blossom, honey
          taken and sugar fed, and the hive's true stores in 14 days.
  rust    one row per coffee unit per day: leaf-rust scouting by people, rover and drone,
          Bordeaux, weather, and the worst true rust and borer levels in the next 28 days
          (the pest-risk labels), with the Phase 4 risk forecasts.

    uv run python -m coffwe.learn datasets borer
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from coffwe.learn.harness import TRAIN_SEEDS, VALIDATION_SEEDS

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "data" / "learn"
SEASON = ("2026-10-01", "2027-10-01")


def _conn(db: str):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.validate.run import db_url

    return psycopg.connect(psycopg_url(db_url(db)))


def _df(c, sql: str, cols: list[str], args=()) -> pd.DataFrame:
    return pd.DataFrame(c.execute(sql, args).fetchall(), columns=cols)


def borer_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The borer nowcast's rows for one season."""
    with _conn(db) as c:
        truth = _df(
            c,
            "SELECT day, split_part(entity, ':', 2), value FROM answer_key_daily"
            " WHERE attr = 'cbb_infestation' AND day >= %s AND day < %s",
            ["day", "unit", "truth"],
            SEASON,
        )
        obs = _df(
            c,
            "SELECT day, split_part(tag, '-', 1) || '-' || split_part(tag, '-', 2), source, bored_of_30"
            " FROM plant_observations WHERE bored_of_30 IS NOT NULL AND source IN ('person', 'rover')"
            " AND day >= %s::date - 40 AND day < %s",
            ["day", "unit", "source", "bored"],
            SEASON,
        )
        traps = _df(
            c,
            "SELECT t.counted_on, b.code, t.catch::float / t.traps FROM trap_counts t JOIN blocks b ON b.id = t.block_id"
            " WHERE t.counted_on >= %s::date - 30 AND t.counted_on < %s",
            ["day", "block", "per_trap"],
            SEASON,
        )
        sprays = _df(
            c,
            "SELECT l.done_on, b.code, split_part(l.action, ' ', 1) FROM ipm_log l JOIN blocks b ON b.id = l.block_id"
            " WHERE l.done_on >= %s::date - 120 AND l.done_on < %s",
            ["day", "block", "action"],
            SEASON,
        )
        crop = _df(
            c,
            "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), attribute, avg(value)"
            " FROM twin_state WHERE source = 'estimated' AND entity LIKE 'crop:%%'"
            " AND attribute IN ('hanging_kg', 'green_kg') AND time >= %s AND time < %s GROUP BY 1, 2, 3",
            ["day", "unit", "attr", "kg"],
            SEASON,
        )
        wx = _df(
            c,
            "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day >= %s::date - 30 AND day < %s",
            ["day", "rain", "tmean"],
            SEASON,
        )
    for d in (truth, obs, traps, sprays, crop, wx):
        if len(d):
            d["day"] = pd.to_datetime(d["day"])
    truth["truth"] = truth.truth.astype(float)
    obs["bored"] = obs.bored.astype(float) / 30.0
    traps["per_trap"] = traps.per_trap.astype(float)
    crop["kg"] = crop.kg.astype(float)
    wx[["rain", "tmean"]] = wx[["rain", "tmean"]].astype(float)
    crop = crop.pivot_table(index=["day", "unit"], columns="attr", values="kg").reset_index()
    wx = wx.set_index("day").sort_index()
    truth = truth.sort_values(["unit", "day"])
    truth["truth_in_7d"] = truth.groupby("unit").truth.shift(-7)
    truth["block"] = truth.unit.str.split("-").str[0]

    rows = []
    obs_by = {u: g.sort_values("day") for u, g in obs.groupby("unit")}
    traps_by = {b: g.sort_values("day") for b, g in traps.groupby("block")}
    sprays_by = {b: g.sort_values("day") for b, g in sprays.groupby("block")}
    crop_by = {u: g.set_index("day").sort_index() for u, g in crop.groupby("unit")}
    for r in truth.itertuples(index=False):
        d = r.day
        o = obs_by.get(r.unit)
        f = {
            "seed": seed,
            "arm": arm,
            "day": d,
            "unit": r.unit,
            "block": r.block,
            "variety": r.unit.split("-")[1],
            "doy": d.dayofyear,
            "truth": r.truth,
            "truth_in_7d": r.truth_in_7d,
        }
        for w in (7, 14, 28):
            s = o[(o.day > d - timedelta(days=w)) & (o.day <= d)] if o is not None else None
            f[f"scout_n_{w}d"] = 0 if s is None else len(s)
            f[f"scout_mean_{w}d"] = np.nan if s is None or not len(s) else s.bored.mean()
            f[f"rover_share_{w}d"] = (
                np.nan if s is None or not len(s) else (s.source == "rover").mean()
            )
        past = o[o.day <= d] if o is not None else None
        if past is not None and len(past):
            last = past.day.max()
            f["days_since_scouted"] = (d - last).days
            f["last_scout_mean"] = past[past.day == last].bored.mean()
        else:
            f["days_since_scouted"], f["last_scout_mean"] = 99, np.nan
        t = traps_by.get(r.block)
        tp = t[t.day <= d] if t is not None else None
        f["trap_last"] = tp.per_trap.iloc[-1] if tp is not None and len(tp) else np.nan
        f["trap_prev"] = tp.per_trap.iloc[-2] if tp is not None and len(tp) > 1 else np.nan
        f["days_since_trap"] = (d - tp.day.iloc[-1]).days if tp is not None and len(tp) else 99
        sp = sprays_by.get(r.block)
        for action in ("beauveria", "gleaning"):
            done = sp[(sp.action == action) & (sp.day <= d)] if sp is not None else None
            f[f"days_since_{action}"] = (
                (d - done.day.max()).days if done is not None and len(done) else 150
            )
        cr = crop_by.get(r.unit)
        if cr is not None:
            cr = cr[cr.index <= d]
        f["hanging_kg"] = (
            cr.hanging_kg.iloc[-1] if cr is not None and len(cr) and "hanging_kg" in cr else np.nan
        )
        f["green_kg"] = (
            cr.green_kg.iloc[-1] if cr is not None and len(cr) and "green_kg" in cr else np.nan
        )
        w7, w28 = wx.loc[d - timedelta(days=6) : d], wx.loc[d - timedelta(days=27) : d]
        f["rain_7d"], f["rain_28d"] = w7.rain.sum(), w28.rain.sum()
        f["tmean_14d"] = wx.loc[d - timedelta(days=13) : d].tmean.mean()
        rows.append(f)
    return pd.DataFrame(rows)


def build(task: str = "borer", arms=("baseline",), seeds=None, workers: int = 4) -> Path:
    from concurrent.futures import ProcessPoolExecutor

    seeds = list(seeds or [*TRAIN_SEEDS, *VALIDATION_SEEDS])
    jobs = [(f"coffwe_h_s{s}_{a}", s, a) for s in seeds for a in arms]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(pool.map(_one, [(task, *j) for j in jobs]))
    df = pd.concat(parts, ignore_index=True)
    df["split"] = np.where(df.seed.isin(list(VALIDATION_SEEDS)), "validation", "train")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{task}.parquet"
    df.to_parquet(path, index=False)
    return path


def _one(job):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
    task, db, seed, arm = job
    builders = {
        "borer": borer_rows,
        "machine": machine_rows,
        "hive": hive_rows,
        "rust": rust_rows,
        "crop": crop_rows,
        "water": water_rows,
    }
    return builders[task](db, seed, arm)


def machine_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The breakdown model's rows for one season: one per working machine per day -- what the
    machine log says (hour meter since service, recent use, services and failures), never the
    simulator's wear percentage (computed from each machine's true life, which no estate knows)
    -- and whether it failed within the next 30 days. Also the Phase 4 forecast, to compare."""
    with _conn(db) as c:
        st = _df(
            c,
            "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), status,"
            " (detail->>'usage_since_service')::float, detail->>'unit' FROM entity_state"
            " WHERE entity LIKE 'asset:%%' AND time >= %s AND time < %s",
            ["day", "asset", "status", "usage", "unit"],
            SEASON,
        )
        ev = _df(
            c,
            "SELECT e.occurred_on, a.code, e.event_type FROM asset_events e JOIN assets a ON a.id = e.asset_id"
            " WHERE e.occurred_on >= %s::date - 400 AND e.occurred_on < %s::date + 31",
            ["day", "asset", "event"],
            SEASON,
        )
        m6 = _df(
            c,
            "SELECT made_on, split_part(entity, ':', 2), value FROM twin_forecasts"
            " WHERE model = 'machine_failure' AND made_on >= %s AND made_on < %s",
            ["day", "asset", "m6"],
            SEASON,
        )
    for d in (st, ev, m6):
        d["day"] = pd.to_datetime(d["day"])
        d["asset"] = d.asset.str.strip()
    st = st.sort_values(["asset", "day"]).drop_duplicates(["asset", "day"], keep="last")
    st["usage"] = st.usage.astype(float)
    m6["m6"] = m6.m6.astype(float)
    out = []
    for asset, g in st.groupby("asset"):
        g = g.set_index("day").sort_index()
        e = ev[ev.asset == asset]
        fails = sorted(e[e.event == "failure"].day)
        services = sorted(e[e.event.isin(["maintenance", "repair"])].day)
        u = g.usage
        used = (
            u.diff().clip(lower=0).fillna(0)
        )  # (a service resets the meter: count no use that day)
        g = g.assign(usage_30d=used.rolling(30, min_periods=1).sum())
        for d, r in g.iterrows():
            if r.status != "operational":
                continue
            nxt = next((f for f in fails if d < f <= d + timedelta(days=30)), None)
            last_s = max((s for s in services if s <= d), default=None)
            last_f = max((f for f in fails if f <= d), default=None)
            out.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "day": d,
                    "asset": asset,
                    "kind": asset.split("-")[0],
                    "unit": r.unit,
                    "usage": r.usage,
                    "usage_30d": r.usage_30d,
                    "month": d.month,
                    "days_since_service": (d - last_s).days if last_s is not None else 999,
                    "days_since_failure": (d - last_f).days if last_f is not None else 999,
                    "failures_365d": sum(1 for f in fails if d - timedelta(days=365) < f <= d),
                    "fail_30d": int(nxt is not None),
                }
            )
    df = pd.DataFrame(out)
    return df.merge(m6, on=["day", "asset"], how="left") if len(df) else df


def hive_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The hive-stores forecast's rows for one season: one per hive per day -- the twin's
    estimate of its stores and strength and their recent change, the weather, a coffee blossom
    nearby, honey taken and sugar fed -- and its true stores in 14 days. Also the Phase 4
    forecast for that day, to compare."""
    with _conn(db) as c:
        est = _df(
            c,
            "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), attribute, avg(value), avg(sd)"
            " FROM twin_state WHERE source = 'estimated' AND entity LIKE 'hive:%%' AND time >= %s AND time < %s GROUP BY 1, 2, 3",
            ["day", "hive", "attr", "v", "sd"],
            SEASON,
        )
        truth = _df(
            c,
            "SELECT day, split_part(entity, ':', 2), value FROM answer_key_daily WHERE attr = 'stores_kg' AND day >= %s AND day < %s::date + 15",
            ["day", "hive", "true_kg"],
            SEASON,
        )
        m6 = _df(
            c,
            "SELECT made_on, split_part(entity, ':', 2), value FROM twin_forecasts WHERE model = 'hive_stores'"
            " AND target_day = made_on + 14 AND made_on >= %s AND made_on < %s",
            ["day", "hive", "m6"],
            SEASON,
        )
        harv = _df(
            c,
            "SELECT x.harvested_on, h.code FROM honey_harvests x JOIN hives h ON h.id = x.hive_id",
            ["day", "hive"],
        )
        fed = _df(
            c,
            "SELECT x.fed_on, h.code, x.sugar_kg FROM hive_feedings x JOIN hives h ON h.id = x.hive_id",
            ["day", "hive", "kg"],
        )
        bloom = _df(
            c, "SELECT opened_on, avg(opened_pct) FROM blossom_records GROUP BY 1", ["day", "pct"]
        )
        wx = _df(
            c,
            "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day >= %s::date - 30 AND day < %s",
            ["day", "rain", "tmean"],
            SEASON,
        )
    for d in (est, truth, m6, harv, fed, bloom, wx):
        if len(d):
            d["day"] = pd.to_datetime(d["day"])
            if "hive" in d:
                d["hive"] = d.hive.str.strip()
    if not len(est):
        return pd.DataFrame()
    est[["v", "sd"]] = est[["v", "sd"]].astype(float)
    s = est[est.attr == "stores_kg"].rename(columns={"v": "stores", "sd": "stores_sd"})[
        ["day", "hive", "stores", "stores_sd"]
    ]
    f = est[est.attr == "strength_frames"].rename(columns={"v": "frames"})[
        ["day", "hive", "frames"]
    ]
    df = s.merge(f, on=["day", "hive"], how="left").sort_values(["hive", "day"])
    for lag in (7, 14):  # (by date, not by row: a hive with a gap has no estimate that day)
        past = df[["day", "hive", "stores", "frames"]].assign(day=df.day + pd.Timedelta(days=lag))
        past = past.rename(columns={"stores": "s_past", "frames": "f_past"})
        df = df.merge(past, on=["day", "hive"], how="left")
        df[f"stores_change_{lag}d"] = df.stores - df.s_past
        df[f"frames_change_{lag}d"] = df.frames - df.f_past
        df = df.drop(columns=["s_past", "f_past"])
    truth["true_kg"] = truth.true_kg.astype(float)
    t14 = truth.assign(day=truth.day - pd.Timedelta(days=14)).rename(
        columns={"true_kg": "true_in_14d"}
    )
    df = df.merge(t14, on=["day", "hive"], how="left").merge(
        truth.rename(columns={"true_kg": "true_now"}), on=["day", "hive"], how="left"
    )
    m6["m6"] = m6.m6.astype(float)
    df = df.merge(m6, on=["day", "hive"], how="left")
    wx = wx.set_index("day").sort_index().astype(float)
    bloom = bloom.set_index("day").sort_index()
    rows = []
    for r in df.itertuples(index=False):
        d = r.day
        h = harv[(harv.hive == r.hive) & (harv.day <= d)]
        fe = fed[(fed.hive == r.hive) & (fed.day > d - timedelta(days=14)) & (fed.day <= d)]
        rows.append(
            {
                "rain_14d": wx.loc[d - timedelta(days=13) : d].rain.sum(),
                "rain_28d": wx.loc[d - timedelta(days=27) : d].rain.sum(),
                "tmean_14d": wx.loc[d - timedelta(days=13) : d].tmean.mean(),
                "bloom_14d": float(bloom.loc[d - timedelta(days=13) : d].pct.sum())
                if len(bloom)
                else 0.0,
                "days_since_harvest": (d - h.day.max()).days if len(h) else 999,
                "fed_kg_14d": float(fe.kg.astype(float).sum()),
            }
        )
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["doy"] = df.day.dt.dayofyear
    df["seed"], df["arm"] = seed, arm
    return df[df.true_in_14d.notna()]


def rust_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The pest-risk rows for one season: one per coffee unit per day, with leaf-rust scouting
    from people, the rover and the drone (each its own columns), Bordeaux, weather, the true
    rust and borer levels (for the labels), and the Phase 4 risk forecasts, to compare."""
    with _conn(db) as c:
        truth = _df(
            c,
            "SELECT day, split_part(entity, ':', 2), attr, value FROM answer_key_daily"
            " WHERE attr IN ('rust_incidence', 'cbb_infestation') AND day >= %s AND day < %s::date + 29",
            ["day", "unit", "attr", "v"],
            SEASON,
        )
        obs = _df(
            c,
            "SELECT day, split_part(tag, '-', 1) || '-' || split_part(tag, '-', 2), source, (rust_class >= 2)::int"
            " FROM plant_observations WHERE rust_class IS NOT NULL AND day >= %s::date - 40 AND day < %s",
            ["day", "unit", "source", "rusty"],
            SEASON,
        )
        sprays = _df(
            c,
            "SELECT l.done_on, b.code FROM ipm_log l JOIN blocks b ON b.id = l.block_id"
            " WHERE l.action LIKE 'bordeaux%%' AND l.done_on >= %s::date - 200 AND l.done_on < %s",
            ["day", "block"],
            SEASON,
        )
        m6 = _df(
            c,
            "SELECT made_on, split_part(entity, ':', 2), model, value FROM twin_forecasts"
            " WHERE model IN ('rust_risk', 'borer_risk') AND made_on >= %s AND made_on < %s",
            ["day", "unit", "model", "v"],
            SEASON,
        )
        wx = _df(
            c,
            "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day >= %s::date - 30 AND day < %s",
            ["day", "rain", "tmean"],
            SEASON,
        )
    for d in (truth, obs, sprays, m6, wx):
        if len(d):
            d["day"] = pd.to_datetime(d["day"])
    truth["v"] = truth.v.astype(float)
    tw = (
        truth.pivot_table(index=["day", "unit"], columns="attr", values="v")
        .reset_index()
        .sort_values(["unit", "day"])
    )
    out = []
    for unit, g in tw.groupby("unit"):
        g = g.set_index("day").sort_index()
        # the worst level in the next 28 days (the label: does it cross the threshold?)
        for col, name in (("rust_incidence", "rust_max_28d"), ("cbb_infestation", "borer_max_28d")):
            fut = g[col][::-1].rolling(28, min_periods=1).max()[::-1].shift(-1)
            g[name] = fut
        g["unit"] = unit
        out.append(g.reset_index())
    tw = pd.concat(out)
    tw = tw[(tw.day >= SEASON[0]) & (tw.day < SEASON[1])]
    m6["v"] = m6.v.astype(float)
    m6w = (
        m6.pivot_table(index=["day", "unit"], columns="model", values="v")
        .reset_index()
        .rename(columns={"rust_risk": "m6_rust", "borer_risk": "m6_borer"})
    )
    tw = tw.merge(m6w, on=["day", "unit"], how="left")
    wx = wx.set_index("day").sort_index().astype(float)
    obs["rusty"] = obs.rusty.astype(float)
    obs_by = {u: g.sort_values("day") for u, g in obs.groupby("unit")}
    rows = []
    for r in tw.itertuples(index=False):
        d, o = r.day, obs_by.get(r.unit)
        f = {
            "seed": seed,
            "arm": arm,
            "day": d,
            "unit": r.unit,
            "block": r.unit.split("-")[0],
            "variety": r.unit.split("-")[1],
            "doy": d.dayofyear,
            "rust_now": r.rust_incidence,
            "borer_now": r.cbb_infestation,
            "rust_max_28d": r.rust_max_28d,
            "borer_max_28d": r.borer_max_28d,
            "m6_rust": getattr(r, "m6_rust", np.nan),
            "m6_borer": getattr(r, "m6_borer", np.nan),
        }
        for src in ("person", "rover", "drone"):
            for w in (7, 14, 28):
                s = (
                    o[(o.source == src) & (o.day > d - timedelta(days=w)) & (o.day <= d)]
                    if o is not None
                    else None
                )
                f[f"{src}_n_{w}d"] = 0 if s is None else len(s)
                f[f"{src}_rusty_{w}d"] = np.nan if s is None or not len(s) else s.rusty.mean()
        sp = sprays[(sprays.block == f["block"]) & (sprays.day <= d)]
        f["days_since_bordeaux"] = (d - sp.day.max()).days if len(sp) else 250
        f["rain_14d"], f["rain_28d"] = (
            wx.loc[d - timedelta(days=13) : d].rain.sum(),
            wx.loc[d - timedelta(days=27) : d].rain.sum(),
        )
        f["wet_days_14d"] = int((wx.loc[d - timedelta(days=13) : d].rain > 2).sum())
        f["tmean_14d"] = wx.loc[d - timedelta(days=13) : d].tmean.mean()
        rows.append(f)
    return pd.DataFrame(rows)


def crop_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The ripe-tomorrow model's rows for one season (November-April): the inputs from
    features.crop_frame, and the label -- cherry ripe at the end of the day plus what ripens the
    next day: what the next day's crew will find."""
    from datetime import date as _date

    from coffwe.learn.features import crop_frame

    with _conn(db) as c:
        x = crop_frame(c, _date(2026, 11, 1), _date(2027, 4, 30))
        truth = _df(
            c,
            "SELECT day, split_part(entity, ':', 2), attr, value FROM answer_key_daily WHERE attr IN ('ripe_kg', 'ripened_kg')"
            " AND day BETWEEN '2026-11-01' AND '2027-05-01'",
            ["day", "unit", "attr", "v"],
        )
    if not len(x):
        return x
    truth["day"] = pd.to_datetime(truth.day)
    truth["v"] = truth.v.astype(float)
    t = truth.pivot_table(index=["day", "unit"], columns="attr", values="v").reset_index()
    nxt = (
        t[["day", "unit", "ripened_kg"]]
        .assign(day=t.day - pd.Timedelta(days=1))
        .rename(columns={"ripened_kg": "ripens_tomorrow"})
    )
    t = t.merge(nxt, on=["day", "unit"], how="left")
    t["pickable_tomorrow"] = t.ripe_kg + t.ripens_tomorrow
    x["day"] = pd.to_datetime(x.day)
    x = x.merge(t[["day", "unit", "ripe_kg", "pickable_tomorrow"]], on=["day", "unit"], how="inner")
    x["seed"], x["arm"] = seed, arm
    return x[x.pickable_tomorrow.notna()]


def water_rows(db: str, seed: int, arm: str) -> pd.DataFrame:
    """The available-water model's rows for one season: the inputs from features.water_frame, the
    true available water 3 days on (the answer key's soil moisture through the soil model, as the
    twin computes it), and the Phase 4 soil forecast for that day, to compare."""
    from datetime import date as _date

    from coffwe.estate_data import BLOCKS
    from coffwe.learn.features import water_frame
    from coffwe.sim.soil import SoilModel

    m = SoilModel(BLOCKS)
    fc_, wp_ = m.s_fc / m.depth_mm, m.s_wp / m.depth_mm
    bounds = {b.code: (wp_[i], fc_[i]) for i, b in enumerate(BLOCKS)}
    with _conn(db) as c:
        x = water_frame(c, _date(2026, 10, 1), _date(2027, 9, 27))
        truth = _df(
            c,
            "SELECT day, split_part(entity, ':', 2), value FROM answer_key_daily WHERE attr = 'soil_moisture'"
            " AND entity LIKE 'block:%%'",
            ["day", "block", "sm"],
        )
        m6 = _df(
            c,
            "SELECT made_on, split_part(entity, ':', 2), (detail->>'available')::float FROM twin_forecasts"
            " WHERE model = 'soil_moisture' AND target_day = made_on + 3",
            ["day", "block", "m6_avail"],
        )
    if not len(x):
        return x
    truth["sm"] = truth.sm.astype(float)
    truth["avail_true"] = [
        (s - bounds[b][0]) / (bounds[b][1] - bounds[b][0])
        for s, b in zip(truth.sm, truth.block, strict=True)
    ]
    t3 = truth.assign(day=pd.to_datetime(truth.day) - pd.Timedelta(days=3))[
        ["day", "block", "avail_true"]
    ].rename(columns={"avail_true": "avail_in_3d"})
    x["day"] = pd.to_datetime(x.day)
    m6["day"] = pd.to_datetime(m6.day)
    x = x.merge(t3, on=["day", "block"], how="inner").merge(m6, on=["day", "block"], how="left")
    x["seed"], x["arm"] = seed, arm
    return x
