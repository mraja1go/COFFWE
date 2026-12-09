"""Turn one simulated run into the M6 datasets: features from what the estate *knows*,
targets from the *truth*.

What the estate knows, here, is what it would have had live:
  sensors     every reading the Phase 3 devices make of the truth (bias, drift, noise,
              stuck spells, spikes, a clogging rain gauge) -- the mast and the ten field
              stations
  the twin    its soil-water filter (M4) run over the season on those readings
  records     the regional weather forecast, the blossom diary, the crop count, soil tests,
              scouting, trap counts, the sprays (the IPM log), the picking register
Targets come from the simulator's truth: the soil water, the weather, rust and borer, the
harvest -- and, for the fault detector, each reading's fault label.

Every frame carries `seed` (models are tested on seeds they never saw) and is compact: a
few MB per seed.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from coffwe.estate_data import BLOCKS
from coffwe.feed.devices import measure
from coffwe.feed.truth import ParquetTruthSource
from coffwe.sim.soil import SOIL_TYPES
from coffwe.sim.truth import TruthStore
from coffwe.twin.soilwater import SoilWaterFilter

RECORDS_FROM = date(2027, 1, 1)  # (the estate's records start 25 Nov 2026: full from here)
WX = ("rainfall", "air_temperature", "relative_humidity", "solar_radiation", "barometric_pressure")
FS = ("soil_moisture", "air_temperature", "relative_humidity", "leaf_wetness")
LEADS = range(1, 8)
RUST_EVENT, BORER_EVENT = 0.15, 0.05  # leaf share / bored share: what a spray threshold means
RISK_HORIZON = 28  # days ahead for the risk models
FAULT_YEAR = 2027  # one year of every reading for the fault detector (it's a lot of rows)
BLOCK = {b.code: b for b in BLOCKS}


def _doy(days) -> tuple[np.ndarray, np.ndarray]:
    d = pd.to_datetime(pd.Series(days)).dt.day_of_year.to_numpy()
    return np.sin(2 * np.pi * d / 365.25), np.cos(2 * np.pi * d / 365.25)


def observe(run_dir, seed: int) -> pd.DataFrame:
    """Every reading the mast and the field stations make (the device model, faults and
    all): sensor, station, measurement, measured_at, value, true_value, fault."""
    src = ParquetTruthSource(run_dir)
    out = []
    for ref in src.sensors():
        st, m = ref.station_code, ref.measurement
        if (st == "WX-CORE" and m in WX) or (st.startswith("FS-") and m in FS):
            r = measure(ref, src.series(ref), seed=seed)
            r["sensor"], r["station"], r["measurement"] = ref.code, st, m
            out.append(
                r[
                    [
                        "sensor",
                        "station",
                        "measurement",
                        "measured_at",
                        "value",
                        "true_value",
                        "fault",
                    ]
                ]
            )
    return pd.concat(out, ignore_index=True)


def twin_soil(obs: pd.DataFrame) -> pd.DataFrame:
    """The twin's soil-water filter over the run, on the observed readings: per day and
    block, the end-of-day estimate (mean, sd) and the probe bias it has learned."""
    wx = {}
    for m in WX:
        s = obs[obs.sensor == f"WX-CORE-{m}"].set_index("measured_at")["value"]
        h = s.resample("1h")
        wx[m] = h.sum() * 4 / h.count() if m == "rainfall" else h.mean()
    wx = pd.DataFrame(wx).ffill().fillna(0.0)
    probes = obs[obs.measurement == "soil_moisture"].copy()
    probes["hour"] = probes.measured_at.dt.floor("1h")
    by_hour = {h: g for h, g in probes.groupby("hour")}
    f = SoilWaterFilter(seed=1)
    rows = []
    for t, w in wx.iterrows():
        f.predict(w.to_dict())
        g = by_hour.get(t)
        rd = {} if g is None else {st[3:]: list(v) for st, v in g.groupby("station")["value"]}
        f.update(rd, t)
        if t.hour == 23:
            for code, e in f.estimate().items():
                rows.append(
                    (t.date(), code, *e["soil_moisture"], *e["available_water"], e["probe_bias"][0])
                )
    return pd.DataFrame(
        rows,
        columns=[
            "day",
            "block",
            "twin_sm",
            "twin_sm_sd",
            "twin_avail",
            "twin_avail_sd",
            "probe_bias",
        ],
    )


def daily_obs(obs: pd.DataFrame) -> pd.DataFrame:
    """Per day: the mast as observed; per day and block: the field station as observed."""
    o = obs.assign(day=obs.measured_at.dt.date)
    mast = o[o.station == "WX-CORE"].pivot_table(
        index="day", columns="measurement", values="value", aggfunc=["mean", "max", "min", "sum"]
    )
    m = pd.DataFrame(
        {
            "obs_rain": mast[("sum", "rainfall")],
            "obs_tmax": mast[("max", "air_temperature")],
            "obs_tmin": mast[("min", "air_temperature")],
            "obs_tmean": mast[("mean", "air_temperature")],
            "obs_rh": mast[("mean", "relative_humidity")],
            "obs_solar": mast[("mean", "solar_radiation")],
            "obs_pressure": mast[("mean", "barometric_pressure")],
        }
    )
    m["obs_dpressure"] = m.obs_pressure.diff()
    m["obs_rain_3d"] = m.obs_rain.rolling(3, min_periods=1).sum()
    m["obs_rain_7d"] = m.obs_rain.rolling(7, min_periods=1).sum()
    fs = o[o.station.str.startswith("FS-")].copy()
    fs["block"] = fs.station.str[3:]
    b = fs.pivot_table(
        index=["day", "block"], columns="measurement", values="value", aggfunc="mean"
    )
    wet = (
        fs[fs.measurement == "leaf_wetness"]
        .assign(wet=lambda d: d.value >= 50)
        .groupby(["day", "block"])
        .wet.sum()
        / 4
    )
    b = b.rename(
        columns={
            "soil_moisture": "probe_sm",
            "air_temperature": "fs_temp",
            "relative_humidity": "fs_rh",
            "leaf_wetness": "fs_leafwet",
        }
    )
    b["leafwet_h"] = wet
    return m, b.reset_index()


def truth_daily(store: TruthStore) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = store.read("weather_hourly")
    g = w.groupby(w.index.date)
    tw = pd.DataFrame(
        {
            "t_rain": g.rainfall.sum(),
            "t_tmax": g.air_temperature.max(),
            "t_tmin": g.air_temperature.min(),
            "t_rh": g.relative_humidity.mean(),
        }
    )
    bh = store.read("block_hourly")
    tb = bh.groupby([bh.index.date, "block_code"]).soil_moisture.mean().rename("t_sm")
    tb.index.names = ["day", "block"]
    return tw, tb.reset_index()


# --- the datasets ---------------------------------------------------------------------------


def soil_dataset(seed, mast, fsb, twin, tb, fc: pd.DataFrame) -> pd.DataFrame:
    """Per day and block: what's known tonight -> the true soil water 1..7 days ahead."""
    d = fsb.merge(twin, on=["day", "block"]).merge(mast, left_on="day", right_index=True)
    rain_ahead = (
        fc.pivot_table(index="issued_on", columns="lead_days", values="rain_mm")
        .cumsum(axis=1)
        .add_prefix("fc_rain_")
    )
    chance = fc.pivot_table(
        index="issued_on", columns="lead_days", values="rain_chance"
    ).add_prefix("fc_pop_")
    d = d.merge(rain_ahead, left_on="day", right_index=True).merge(
        chance, left_on="day", right_index=True
    )
    truth = tb.set_index(["day", "block"]).t_sm
    for k in LEADS:
        keys = list(zip(pd.to_datetime(d.day).dt.date + timedelta(days=k), d.block, strict=True))
        d[f"y_sm_{k}"] = truth.reindex(keys).to_numpy()
    d["t_sm_0"] = truth.reindex(list(zip(d.day, d.block, strict=True))).to_numpy()
    for b in BLOCKS:
        s = SOIL_TYPES[b.soil]
        sel = d.block == b.code
        d.loc[sel, "fc"], d.loc[sel, "wp"] = s.field_capacity, s.wilting_point
        d.loc[sel, "shade"] = b.shade_pct / 100
        d.loc[sel, "steep"] = float(b.slope == "steep")
    d["doy_sin"], d["doy_cos"] = _doy(d.day)
    d["seed"] = seed
    return d.dropna(subset=[f"y_sm_{k}" for k in LEADS])


def weather_dataset(seed, mast, tw, fc: pd.DataFrame) -> pd.DataFrame:
    """Per evening forecast and lead: the regional forecast + tonight's mast -> the truth."""
    d = fc.merge(mast, left_on="issued_on", right_index=True)
    d = d.merge(tw, left_on="target_day", right_index=True)
    d["doy_sin"], d["doy_cos"] = _doy(d.target_day)
    d["month"] = pd.to_datetime(d.target_day).dt.month
    d["seed"] = seed
    return d


def pest_dataset(seed, store: TruthStore, fsb: pd.DataFrame, mast: pd.DataFrame) -> pd.DataFrame:
    """Every Monday, per block and variety: what the estate knows (warm leaf-wet hours,
    rain, traps, the last scouting, days since a spray) -> will rust or borer cross the
    spray threshold in the next four weeks? (truth)"""
    pd_ = store.read("pest_daily").reset_index()
    pd_["day"] = pd.to_datetime(pd_.day).dt.date
    truth = pd_.set_index(["day", "block_code", "variety"])
    scout = store.read("scouting_log").reset_index()
    scout["day"] = pd.to_datetime(scout.day).dt.date
    parts = scout.tag.str.split("-", expand=True)
    scout["block"], scout["variety"] = parts[0], parts[1]
    have = set(store.read_info().datasets)  # (an estate with no pest management has neither)
    traps = (
        store.read("trap_counts").reset_index()
        if "trap_counts" in have
        else pd.DataFrame(columns=["day", "block_code", "traps", "catch"])
    )
    traps["day"] = pd.to_datetime(traps.day).dt.date
    ipm = (
        store.read("ipm_log").reset_index()
        if "ipm_log" in have
        else pd.DataFrame(columns=["day", "block_code", "action"])
    )
    ipm["day"] = pd.to_datetime(ipm.day).dt.date
    ipm["action"] = ipm.action.astype(str)
    fsb = fsb.copy()
    fs_temp_ok = (fsb.fs_temp >= 18) & (fsb.fs_temp <= 28)
    fsb["warmwet_h"] = fsb.leafwet_h.where(fs_temp_ok, 0.0)
    fsb = fsb.set_index(["day", "block"]).sort_index()
    rows = []
    mondays = sorted(
        d for d in {x for x, _, _ in truth.index} if d.weekday() == 0 and d >= RECORDS_FROM
    )
    units = sorted({(b, v) for _, b, v in truth.index})
    for d in mondays:
        for block, variety in units:
            win = [d + timedelta(days=k) for k in range(1, RISK_HORIZON + 1)]
            fut = truth.reindex([(x, block, variety) for x in win])
            if fut.rust_incidence.isna().any():
                continue
            past = [d - timedelta(days=k) for k in range(14)]
            f = fsb.reindex([(x, block) for x in past])
            sc = scout[
                (scout.block == block)
                & (scout.variety == variety)
                & (scout.day <= d)
                & (scout.day > d - timedelta(days=14))
            ]
            graded = sc.rust_class.dropna()
            bored = sc.bored_of_30.dropna() / 30
            tr = traps[
                (traps.block_code == block)
                & (traps.day <= d)
                & (traps.day > d - timedelta(days=14))
            ]
            sprays = ipm[(ipm.block_code == block) & (ipm.day <= d)]
            last_bdx = sprays[sprays.action.str.contains("bordeaux")].day.max()
            last_bv = sprays[sprays.action.str.contains("beauveria")].day.max()
            now = truth.loc[(d, block, variety)]
            rows.append(
                {
                    "day": d,
                    "block": block,
                    "variety": variety,
                    "seed": seed,
                    "warmwet_7d": f.warmwet_h.iloc[:7].sum(),
                    "warmwet_14d": f.warmwet_h.sum(),
                    "leafwet_14d": f.leafwet_h.sum(),
                    "fs_temp_14d": f.fs_temp.mean(),
                    "rain_14d": mast.reindex(past).obs_rain.sum(),
                    "scout_rust_share": (graded >= 2).mean() if len(graded) else np.nan,
                    "scout_rust_mean": graded.mean() if len(graded) else np.nan,
                    "scout_bored": bored.mean() if len(bored) else np.nan,
                    "traps_14d": tr.catch.sum() / max(tr.traps.max() if len(tr) else 1, 1),
                    "days_since_bordeaux": (d - last_bdx).days if pd.notna(last_bdx) else 365,
                    "days_since_beauveria": (d - last_bv).days if pd.notna(last_bv) else 365,
                    "arabica": float(variety == "AR"),
                    "shade": BLOCK[block].shade_pct / 100,
                    "t_rust_now": now.rust_incidence,
                    "t_borer_now": now.cbb_infestation,
                    # the question is about a block that's below the threshold today: will it
                    # cross in the next four weeks? (NaN = already over: not asked)
                    "y_rust": np.nan
                    if now.rust_incidence >= RUST_EVENT
                    else float(fut.rust_incidence.max() >= RUST_EVENT),
                    "y_borer": np.nan
                    if now.cbb_infestation >= BORER_EVENT
                    else float(fut.cbb_infestation.max() >= BORER_EVENT),
                }
            )
    d = pd.DataFrame(rows)
    d["doy_sin"], d["doy_cos"] = _doy(d.day)
    return d


def yield_dataset(seed, store: TruthStore, mast: pd.DataFrame, run_end: date) -> pd.DataFrame:
    """Per season, block and variety, forecast twice -- 1 June (after the blossom) and
    16 October (with the crop count) -- from the records -> the season's harvest (truth)."""
    diary = store.read("blossom_diary").reset_index()
    diary["day"] = pd.to_datetime(diary.day).dt.date
    counts = store.read("crop_counts").reset_index()
    counts["day"] = pd.to_datetime(counts.day).dt.date
    soil = (
        store.read("soil_tests").reset_index()
        if "soil_tests" in store.read_info().datasets
        else None
    )
    picks = store.read("harvest_daily").reset_index()
    picks["date"] = pd.to_datetime(picks.date).dt.date
    rows = []
    for year in range(RECORDS_FROM.year, run_end.year):
        season = (date(year, 10, 1), date(year + 1, 5, 1))
        for b in BLOCKS:
            for v in ("AR", "RB"):
                plants = b.plantings.get(v)
                if not plants:
                    continue
                got = picks[
                    (picks.block_code == b.code)
                    & (picks.variety == v)
                    & (picks.date >= season[0])
                    & (picks.date < season[1])
                ]
                if season[1] > run_end:
                    continue  # (the run ended before the season did)
                bl = diary[
                    (diary.block_code == b.code)
                    & (diary.variety == v)
                    & (diary.day >= date(year, 1, 1))
                    & (diary.day < date(year, 6, 1))
                ]
                for asof, tag in ((date(year, 6, 1), "jun"), (date(year, 10, 16), "oct")):
                    rain = mast.reindex(
                        [
                            date(year, 1, 1) + timedelta(days=k)
                            for k in range((asof - date(year, 1, 1)).days)
                        ]
                    ).obs_rain
                    cc = counts[
                        (counts.block_code == b.code)
                        & (counts.variety == v)
                        & (counts.day <= asof)
                        & (counts.day > asof - timedelta(days=30))
                    ]
                    st = None
                    if soil is not None:
                        s_ = soil[
                            (soil.block_code == b.code) & (pd.to_datetime(soil.day).dt.date <= asof)
                        ]
                        st = s_.iloc[-1] if len(s_) else None
                    rows.append(
                        {
                            "season": year,
                            "asof": tag,
                            "block": b.code,
                            "variety": v,
                            "seed": seed,
                            "plants": plants,
                            "arabica": float(v == "AR"),
                            "shade": b.shade_pct / 100,
                            "elev": (b.elevation_min_m + b.elevation_max_m) / 2,
                            "blossom_events": len(bl),
                            "blossom_pct": bl.opened_pct.sum(),
                            "first_blossom_doy": bl.day.min().timetuple().tm_yday
                            if len(bl)
                            else np.nan,
                            "rain_jan_may": rain.iloc[:151].sum(),
                            "rain_to_date": rain.sum(),
                            "dry_days_mar_may": int((rain.iloc[59:151] < 1).sum()),
                            "count_kg_per_bush": cc.est_kg_per_bush.iloc[-1] if len(cc) else np.nan,
                            "soil_n": st.n_kg_ha if st is not None else np.nan,
                            "soil_k": st.k_kg_ha if st is not None else np.nan,
                            "soil_ph": st.ph if st is not None else np.nan,
                            "y_kg": got.picked_kg.sum(),
                            "y_kg_per_plant": got.picked_kg.sum() / plants,
                        }
                    )
    return pd.DataFrame(rows)


def fault_dataset(seed, obs: pd.DataFrame, ok_rate: float = 1.0) -> pd.DataFrame:
    """One year of every reading of the continuous sensors, with features a detector can
    use (and M5's rules use): the step from the previous and to the next reading, the run
    of identical values, local spread, the gap to the same measurement at other stations,
    whether it sits at a physical limit -> its fault label (stuck / spike / ok)."""
    o = obs[
        (obs.measured_at.dt.year == FAULT_YEAR)
        & obs.measurement.isin(
            ["soil_moisture", "air_temperature", "relative_humidity", "solar_radiation"]
        )
    ]
    o = o.sort_values(["sensor", "measured_at"]).copy()
    g = o.groupby("sensor").value
    o["d_prev"] = g.diff()
    o["d_next"] = -g.diff(-1)
    same = (o.d_prev == 0).astype(int)
    run_id = (same == 0).groupby(o.sensor).cumsum()
    o["run"] = same.groupby([o.sensor, run_id]).cumsum() + 1
    o["roll_sd"] = g.transform(lambda s: s.rolling(8, min_periods=2).std())
    med = o.groupby(["measurement", "measured_at"]).value.transform("median")
    o["d_peers"] = o.value - med
    lo = o.measurement.map(
        {
            "soil_moisture": 0.0,
            "relative_humidity": 0.0,
            "solar_radiation": 0.0,
            "air_temperature": -99.0,
        }
    )
    hi = o.measurement.map({"relative_humidity": 100.0}).fillna(np.inf)
    o["at_limit"] = ((o.value <= lo) | (o.value >= hi)).astype(float)
    o["meas"] = o.measurement.map(
        {"soil_moisture": 0, "air_temperature": 1, "relative_humidity": 2, "solar_radiation": 3}
    )
    o["label"] = o.fault.where(o.fault.isin(["stuck", "spike"]), "ok")
    o["seed"] = seed
    # (training seeds keep every faulty reading and a sample of the healthy ones, weighted
    # back up; test seeds keep everything, so the scores see the real rarity of faults)
    keep = (o.label != "ok") | (np.random.default_rng(seed).random(len(o)) < ok_rate)
    o = o[keep].copy()
    o["w"] = np.where(o.label == "ok", 1 / ok_rate, 1.0)
    return o[
        [
            "seed",
            "w",
            "sensor",
            "measurement",
            "measured_at",
            "value",
            "meas",
            "d_prev",
            "d_next",
            "run",
            "roll_sd",
            "d_peers",
            "at_limit",
            "label",
        ]
    ]
