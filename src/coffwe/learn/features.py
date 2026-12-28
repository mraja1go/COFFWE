# ruff: noqa: E501
"""Phase 6 M3: the models' inputs for one evening, from the estate's database -- what a learned
brain feeds its models when it decides.

They must be exactly what the models were trained on (coffwe.learn.datasets), or a model would
silently see something else. So the history behind each "days since" input is capped (`cap`,
applied to the training data and to these alike) and a test compares these with the datasets'
rows for the same day (tests/test_learned.py).
"""

from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from coffwe.estate_data import BLOCKS

CAPS = {  # (days) -- what an agronomist would treat as "a long time ago" anyway
    "days_since_scouted": 60,
    "days_since_trap": 60,
    "days_since_beauveria": 150,
    "days_since_gleaning": 150,
    "days_since_bordeaux": 150,
    "days_since_harvest": 120,
    "days_since_service": 365,
    "days_since_failure": 365,
}
LOOKBACK = 400  # days of records read for one evening (longer than every cap)
UNITS = [f"{b.code}-{v}" for b in BLOCKS for v in ("AR", "RB") if v in b.plantings]


def cap(df: pd.DataFrame) -> pd.DataFrame:
    """Cap each "days since" input; a last scouting older than its cap says nothing."""
    df = df.copy()
    for col, n in CAPS.items():
        if col in df:
            if col == "days_since_scouted" and "last_scout_mean" in df:
                df.loc[df[col] > n, "last_scout_mean"] = np.nan
            df[col] = df[col].clip(upper=n)
    return df


def _q(c, sql, cols, args):
    return pd.DataFrame(c.execute(sql, args).fetchall(), columns=cols)


def borer_today(c, day: date) -> pd.DataFrame:
    """The borer nowcast's (and borer risk's) inputs for every coffee unit, on `day` evening."""
    d0 = day - timedelta(days=LOOKBACK)
    obs = _q(
        c,
        "SELECT day, split_part(tag, '-', 1) || '-' || split_part(tag, '-', 2), source, bored_of_30 FROM plant_observations"
        " WHERE bored_of_30 IS NOT NULL AND source IN ('person', 'rover') AND day > %s AND day <= %s",
        ["day", "unit", "source", "bored"],
        (d0, day),
    )
    traps = _q(
        c,
        "SELECT t.counted_on, b.code, t.catch::float / t.traps FROM trap_counts t JOIN blocks b ON b.id = t.block_id"
        " WHERE t.counted_on > %s AND t.counted_on <= %s",
        ["day", "block", "per_trap"],
        (d0, day),
    )
    sprays = _q(
        c,
        "SELECT l.done_on, b.code, split_part(l.action, ' ', 1) FROM ipm_log l JOIN blocks b ON b.id = l.block_id"
        " WHERE l.done_on > %s AND l.done_on <= %s",
        ["day", "block", "action"],
        (d0, day),
    )
    end = datetime.combine(day + timedelta(days=1), datetime.min.time())
    crop = _q(
        c,
        "SELECT DISTINCT ON (entity, attribute) split_part(entity, ':', 2), attribute, value FROM twin_state"
        " WHERE source = 'estimated' AND entity LIKE 'crop:%%' AND attribute IN ('hanging_kg', 'green_kg')"
        " AND (time AT TIME ZONE 'Asia/Kolkata') < %s ORDER BY entity, attribute, time DESC",
        ["unit", "attr", "kg"],
        (end,),
    )
    wx = _q(
        c,
        "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day > %s AND day <= %s",
        ["day", "rain", "tmean"],
        (day - timedelta(days=28), day),
    )
    obs["bored"] = obs.bored.astype(float) / 30.0
    rows = []
    for unit in UNITS:
        block = unit.split("-")[0]
        o = obs[obs.unit == unit]
        f = {
            "unit": unit,
            "block": block,
            "variety": unit.split("-")[1],
            "doy": pd.Timestamp(day).dayofyear,
        }
        for w in (7, 14, 28):
            s = o[o.day > day - timedelta(days=w)]
            f[f"scout_n_{w}d"] = len(s)
            f[f"scout_mean_{w}d"] = s.bored.mean() if len(s) else np.nan
            f[f"rover_share_{w}d"] = (s.source == "rover").mean() if len(s) else np.nan
        if len(o):
            last = o.day.max()
            f["days_since_scouted"], f["last_scout_mean"] = (
                (day - last).days,
                o[o.day == last].bored.mean(),
            )
        else:
            f["days_since_scouted"], f["last_scout_mean"] = 99, np.nan
        t = traps[traps.block == block].sort_values("day")
        f["trap_last"] = float(t.per_trap.iloc[-1]) if len(t) else np.nan
        f["trap_prev"] = float(t.per_trap.iloc[-2]) if len(t) > 1 else np.nan
        f["days_since_trap"] = (day - t.day.iloc[-1]).days if len(t) else 99
        for action in ("beauveria", "gleaning"):
            done = sprays[(sprays.block == block) & (sprays.action == action)]
            f[f"days_since_{action}"] = (day - done.day.max()).days if len(done) else 150
        cr = crop[crop.unit == unit].set_index("attr").kg
        f["hanging_kg"] = float(cr["hanging_kg"]) if "hanging_kg" in cr else np.nan
        f["green_kg"] = float(cr["green_kg"]) if "green_kg" in cr else np.nan
        f["rain_7d"] = float(wx[wx.day > day - timedelta(days=7)].rain.astype(float).sum())
        f["rain_28d"] = float(wx.rain.astype(float).sum())
        f["tmean_14d"] = float(wx[wx.day > day - timedelta(days=14)].tmean.astype(float).mean())
        rows.append(f)
    return cap(pd.DataFrame(rows))


def rust_today(c, day: date) -> pd.DataFrame:
    """The rust risk's inputs for every Arabica unit, on `day` evening."""
    d0 = day - timedelta(days=LOOKBACK)
    obs = _q(
        c,
        "SELECT day, split_part(tag, '-', 1) || '-' || split_part(tag, '-', 2), source, (rust_class >= 2)::int FROM plant_observations"
        " WHERE rust_class IS NOT NULL AND day > %s AND day <= %s",
        ["day", "unit", "source", "rusty"],
        (day - timedelta(days=28), day),
    )
    sprays = _q(
        c,
        "SELECT l.done_on, b.code FROM ipm_log l JOIN blocks b ON b.id = l.block_id WHERE l.action LIKE 'bordeaux%%'"
        " AND l.done_on > %s AND l.done_on <= %s",
        ["day", "block"],
        (d0, day),
    )
    wx = _q(
        c,
        "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day > %s AND day <= %s",
        ["day", "rain", "tmean"],
        (day - timedelta(days=28), day),
    )
    obs["rusty"] = obs.rusty.astype(float)
    wx[["rain", "tmean"]] = wx[["rain", "tmean"]].astype(float)
    rows = []
    for unit in (u for u in UNITS if u.endswith("-AR")):
        block, o = unit.split("-")[0], obs[obs.unit == unit]
        f = {"unit": unit, "block": block, "doy": pd.Timestamp(day).dayofyear}
        for src in ("person", "rover", "drone"):
            for w in (7, 14, 28):
                s = o[(o.source == src) & (o.day > day - timedelta(days=w))]
                f[f"{src}_n_{w}d"] = len(s)
                f[f"{src}_rusty_{w}d"] = s.rusty.mean() if len(s) else np.nan
        sp = sprays[sprays.block == block]
        f["days_since_bordeaux"] = (day - sp.day.max()).days if len(sp) else 250
        w14 = wx[wx.day > day - timedelta(days=14)]
        f["rain_14d"], f["rain_28d"] = float(w14.rain.sum()), float(wx.rain.sum())
        f["wet_days_14d"] = int((w14.rain > 2).sum())
        f["tmean_14d"] = float(w14.tmean.mean())
        rows.append(f)
    return cap(pd.DataFrame(rows))


def hive_today(c, day: date) -> pd.DataFrame:
    """The hive-stores forecast's inputs for every hive the twin estimates, on `day` evening."""
    est = _q(
        c,
        "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), attribute, avg(value), avg(sd)"
        " FROM twin_state WHERE source = 'estimated' AND entity LIKE 'hive:%%' AND (time AT TIME ZONE 'Asia/Kolkata')::date"
        " IN (%s, %s, %s) GROUP BY 1, 2, 3",
        ["day", "hive", "attr", "v", "sd"],
        (day, day - timedelta(days=7), day - timedelta(days=14)),
    )
    harv = _q(
        c,
        "SELECT h.code, max(x.harvested_on) FROM honey_harvests x JOIN hives h ON h.id = x.hive_id"
        " WHERE x.harvested_on <= %s GROUP BY 1",
        ["hive", "last"],
        (day,),
    )
    fed = _q(
        c,
        "SELECT h.code, sum(x.sugar_kg) FROM hive_feedings x JOIN hives h ON h.id = x.hive_id"
        " WHERE x.fed_on > %s AND x.fed_on <= %s GROUP BY 1",
        ["hive", "kg"],
        (day - timedelta(days=14), day),
    )
    bloom = _q(
        c,
        "SELECT opened_on, avg(opened_pct) FROM blossom_records WHERE opened_on > %s AND opened_on <= %s GROUP BY 1",
        ["day", "pct"],
        (day - timedelta(days=14), day),
    )
    wx = _q(
        c,
        "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day > %s AND day <= %s",
        ["day", "rain", "tmean"],
        (day - timedelta(days=28), day),
    )
    for d in (est, harv, fed):
        d["hive"] = d.hive.str.strip()
    est[["v", "sd"]] = est[["v", "sd"]].astype(float)
    wx[["rain", "tmean"]] = wx[["rain", "tmean"]].astype(float)
    last = dict(zip(harv.hive, harv["last"], strict=True))
    fed_kg = dict(zip(fed.hive, fed.kg.astype(float), strict=True))
    w14 = wx[wx.day > day - timedelta(days=14)]
    rows = []

    def val(hive, attr, d, col="v"):
        r = est[(est.hive == hive) & (est.attr == attr) & (est.day == d)]
        return float(r[col].iloc[0]) if len(r) else np.nan

    for hive in sorted(est[est.day == day].hive.unique()):
        s0, f0 = val(hive, "stores_kg", day), val(hive, "strength_frames", day)
        rows.append(
            {
                "hive": hive,
                "stores": s0,
                "stores_sd": val(hive, "stores_kg", day, "sd"),
                "frames": f0,
                "stores_change_7d": s0 - val(hive, "stores_kg", day - timedelta(days=7)),
                "stores_change_14d": s0 - val(hive, "stores_kg", day - timedelta(days=14)),
                "frames_change_7d": f0 - val(hive, "strength_frames", day - timedelta(days=7)),
                "frames_change_14d": f0 - val(hive, "strength_frames", day - timedelta(days=14)),
                "rain_14d": float(w14.rain.sum()),
                "rain_28d": float(wx.rain.sum()),
                "tmean_14d": float(w14.tmean.mean()),
                "bloom_14d": float(bloom.pct.astype(float).sum()) if len(bloom) else 0.0,
                "days_since_harvest": (day - last[hive]).days if hive in last else 999,
                "fed_kg_14d": fed_kg.get(hive, 0.0),
                "doy": pd.Timestamp(day).dayofyear,
            }
        )
    return cap(pd.DataFrame(rows))


def machine_today(c, day: date) -> pd.DataFrame:
    """The breakdown model's inputs for every working machine, on `day` evening."""
    st = _q(
        c,
        "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), status, (detail->>'usage_since_service')::float"
        " FROM entity_state WHERE entity LIKE 'asset:%%' AND (time AT TIME ZONE 'Asia/Kolkata')::date > %s"
        " AND (time AT TIME ZONE 'Asia/Kolkata')::date <= %s",
        ["day", "asset", "status", "usage"],
        (day - timedelta(days=31), day),  # (30 days of use: 31 meter readings)
    )
    ev = _q(
        c,
        "SELECT e.occurred_on, a.code, e.event_type FROM asset_events e JOIN assets a ON a.id = e.asset_id"
        " WHERE e.occurred_on > %s AND e.occurred_on <= %s",
        ["day", "asset", "event"],
        (day - timedelta(days=LOOKBACK), day),
    )
    for d in (st, ev):
        d["asset"] = d.asset.str.strip()
    st = st.sort_values(["asset", "day"]).drop_duplicates(["asset", "day"], keep="last")
    st["usage"] = st.usage.astype(float)
    rows = []
    for asset, g in st.groupby("asset"):
        g = g.sort_values("day")
        if g.day.iloc[-1] != day or g.status.iloc[-1] != "operational":
            continue
        used = g.usage.diff().clip(lower=0).fillna(0)
        e = ev[ev.asset == asset]
        fails = e[e.event == "failure"].day
        services = e[e.event.isin(["maintenance", "repair"])].day
        rows.append(
            {
                "asset": asset,
                "kind": asset.split("-")[0],
                "usage": float(g.usage.iloc[-1]),
                "usage_30d": float(used.sum()),
                "month": day.month,
                "days_since_service": (day - services.max()).days if len(services) else 999,
                "days_since_failure": (day - fails.max()).days if len(fails) else 999,
                "failures_365d": int((fails > day - timedelta(days=365)).sum()),
            }
        )
    return cap(pd.DataFrame(rows))


CROP_FEATURES = [
    "ripe",
    "overripe",
    "hanging",
    "green",
    "season_left",
    "ripe_change_1d",
    "picked_today",
    "picked_3d",
    "tmean_7d",
    "rain_3d",
    "rain_7d",
    "doy",
    "variety_ar",
]


def crop_frame(c, d0: date, d1: date) -> pd.DataFrame:
    """The ripe-tomorrow model's inputs for every coffee unit and day in [d0, d1]: the twin's crop
    estimates, the picking register and the weather. (One function for training and deciding.)"""
    est = _q(
        c,
        "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), attribute, avg(value) FROM twin_state"
        " WHERE source = 'estimated' AND entity LIKE 'crop:%%' AND (time AT TIME ZONE 'Asia/Kolkata')::date BETWEEN %s AND %s"
        " GROUP BY 1, 2, 3",
        ["day", "unit", "attr", "v"],
        (d0 - timedelta(days=1), d1),
    )
    picks = _q(
        c,
        "SELECT r.picked_on, b.code || '-' || r.variety, sum(r.picked_kg) FROM picking_register r JOIN blocks b ON b.id = r.block_id"
        " WHERE r.picked_on BETWEEN %s AND %s GROUP BY 1, 2",
        ["day", "unit", "kg"],
        (d0 - timedelta(days=3), d1),
    )
    wx = _q(
        c,
        "SELECT day, rain_mm, tmean_c FROM weather_register WHERE day BETWEEN %s AND %s",
        ["day", "rain", "tmean"],
        (d0 - timedelta(days=7), d1),
    )
    if not len(est):
        return pd.DataFrame()
    est["v"] = est.v.astype(float)
    names = {
        "ripe_kg": "ripe",
        "overripe_kg": "overripe",
        "hanging_kg": "hanging",
        "green_kg": "green",
        "season_left_kg": "season_left",
    }
    w = (
        est.pivot_table(index=["day", "unit"], columns="attr", values="v")
        .rename(columns=names)
        .reset_index()
    )
    prev = (
        w[["day", "unit", "ripe"]]
        .assign(day=w.day + timedelta(days=1))
        .rename(columns={"ripe": "ripe_prev"})
    )
    w = w.merge(prev, on=["day", "unit"], how="left")
    w["ripe_change_1d"] = w.ripe - w.ripe_prev
    picks["unit"] = picks.unit.str.replace(" ", "")
    picks["kg"] = picks.kg.astype(float)
    pk = picks.set_index(["unit", "day"]).kg
    wx[["rain", "tmean"]] = wx[["rain", "tmean"]].astype(float)
    wx = wx.set_index("day").sort_index()
    w = w[(w.day >= d0) & (w.day <= d1)]
    rows = []
    for r in w.itertuples(index=False):
        d = r.day
        f = r._asdict()
        f["picked_today"] = float(pk.get((r.unit, d), 0.0))
        f["picked_3d"] = float(sum(pk.get((r.unit, d - timedelta(days=k)), 0.0) for k in range(3)))
        f["tmean_7d"] = float(wx.loc[d - timedelta(days=6) : d].tmean.mean())
        f["rain_3d"] = float(wx.loc[d - timedelta(days=2) : d].rain.sum())
        f["rain_7d"] = float(wx.loc[d - timedelta(days=6) : d].rain.sum())
        f["doy"] = pd.Timestamp(d).dayofyear
        f["variety_ar"] = int(r.unit.endswith("-AR"))
        rows.append(f)
    return pd.DataFrame(rows).drop(columns=["ripe_prev"])


WATER_FEATURES = [
    "avail",
    "avail_change_3d",
    "rain_fc_3d",
    "rain_3d",
    "rain_7d",
    "rain_14d",
    "tmax_7d",
    "irrigation_ordered_3d",
    "irrigated_7d",
    "doy",
    "block_id",
]


def water_frame(c, d0: date, d1: date) -> pd.DataFrame:
    """The available-water model's inputs for every block and day in [d0, d1]: the twin's soil
    water, its rain forecast, the weather, and irrigation ordered and done. (Training and deciding.)"""
    est = _q(
        c,
        "SELECT (time AT TIME ZONE 'Asia/Kolkata')::date, split_part(entity, ':', 2), avg(value) FROM twin_state"
        " WHERE source = 'estimated' AND entity LIKE 'block:%%' AND attribute = 'available_water'"
        " AND (time AT TIME ZONE 'Asia/Kolkata')::date BETWEEN %s AND %s GROUP BY 1, 2",
        ["day", "block", "avail"],
        (d0 - timedelta(days=3), d1),
    )
    fc = _q(
        c,
        "SELECT made_on, sum(value) FROM twin_forecasts WHERE model = 'weather_rain_mm' AND target_day > made_on"
        " AND target_day <= made_on + 3 AND made_on BETWEEN %s AND %s GROUP BY 1",
        ["day", "rain_fc_3d"],
        (d0, d1),
    )
    wx = _q(
        c,
        "SELECT day, rain_mm, tmax_c FROM weather_register WHERE day BETWEEN %s AND %s",
        ["day", "rain", "tmax"],
        (d0 - timedelta(days=14), d1),
    )
    orders = _q(
        c,
        "SELECT (start_at AT TIME ZONE 'Asia/Kolkata')::date, params->>'block', (params->>'mm')::float, status FROM control_log"
        " WHERE kind = 'order' AND params->>'action' = 'irrigate' AND start_at::date BETWEEN %s AND %s",
        ["day", "block", "mm", "status"],
        (d0 - timedelta(days=8), d1 + timedelta(days=4)),
    )
    if not len(est):
        return pd.DataFrame()
    est["avail"] = est.avail.astype(float)
    prev = est.assign(day=est.day + timedelta(days=3)).rename(columns={"avail": "avail_3d_ago"})
    w = est.merge(prev, on=["day", "block"], how="left")
    w["avail_change_3d"] = w.avail - w.avail_3d_ago
    w = w.merge(fc.assign(rain_fc_3d=fc.rain_fc_3d.astype(float)), on="day", how="left")
    wx[["rain", "tmax"]] = wx[["rain", "tmax"]].astype(float)
    wx = wx.set_index("day").sort_index()
    orders["mm"] = orders.mm.astype(float)
    codes = [b.code for b in BLOCKS]
    w = w[(w.day >= d0) & (w.day <= d1)]
    rows = []
    for r in w.itertuples(index=False):
        d = r.day
        f = r._asdict()
        f["rain_3d"] = float(wx.loc[d - timedelta(days=2) : d].rain.sum())
        f["rain_7d"] = float(wx.loc[d - timedelta(days=6) : d].rain.sum())
        f["rain_14d"] = float(wx.loc[d - timedelta(days=13) : d].rain.sum())
        f["tmax_7d"] = float(wx.loc[d - timedelta(days=6) : d].tmax.mean())
        o = orders[orders.block == r.block]
        f["irrigation_ordered_3d"] = float(
            o[(o.day > d) & (o.day <= d + timedelta(days=3))].mm.sum()
        )
        f["irrigated_7d"] = float(o[(o.day > d - timedelta(days=7)) & (o.day <= d)].mm.sum())
        f["doy"] = pd.Timestamp(d).dayofyear
        f["block_id"] = codes.index(r.block) if r.block in codes else -1
        rows.append(f)
    return pd.DataFrame(rows).drop(columns=["avail_3d_ago"])
