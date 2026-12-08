"""Scoring the twin's estimators against the simulator's truth, offline.

A finished simulator run (data/sim/<run>) has the truth; the Phase 3 virtual devices turn
it into realistic readings (bias, drift, noise, faults). The estimator sees only the
readings; this compares what it believes with what was true. Three numbers matter:

  rmse      how far off the estimate is, typically
  coverage  how often the truth lies inside the twin's +-2 sd (should be ~95%: lower =
            overconfident, much higher = it could have claimed more)
  baselines the raw probe and the physics alone -- the twin should beat both
"""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from coffwe.estate_data import BLOCKS
from coffwe.feed.devices import measure
from coffwe.feed.truth import ParquetTruthSource
from coffwe.twin.soilwater import SoilWaterFilter

WEATHER = (
    "rainfall",
    "air_temperature",
    "relative_humidity",
    "solar_radiation",
    "barometric_pressure",
)


def soil_water(run_dir: Path, start: str, end: str, seed: int = 42, spinup_days: int = 30) -> dict:
    src = ParquetTruthSource(run_dir)
    sensors = {s.code: s for s in src.sensors()}

    def readings(code: str) -> pd.Series:
        r = measure(sensors[code], src.series(sensors[code]), seed=seed)
        return r.set_index("measured_at")["value"].astype(float)

    wx = {}
    for m in WEATHER:
        s = readings(f"WX-CORE-{m}")
        h = s.resample("1h")
        wx[m] = h.sum() * 4 / h.count() if m == "rainfall" else h.mean()
    probes = {b.code: readings(f"FS-{b.code}-soil_moisture") for b in BLOCKS}
    blocks = src._blocks
    truth = blocks.pivot_table(index=blocks.index, columns="block_code", values="soil_moisture")
    hours = pd.date_range(start, end, freq="1h", tz="Asia/Kolkata", inclusive="left")
    twin, physics = SoilWaterFilter(seed=1), SoilWaterFilter(seed=1)
    last = {m: float(wx[m].dropna().iloc[0]) for m in WEATHER}
    est, sd, raw, ol = [], [], [], []
    for h in hours:
        w = {}
        for m in WEATHER:
            v = wx[m].get(h, np.nan)
            w[m] = last[m] if not np.isfinite(v) else float(v)
            last[m] = w[m]
        twin.predict(w)
        physics.predict(w)
        rd = {}
        for b in BLOCKS:
            v = probes[b.code].loc[h : h + pd.Timedelta(minutes=45)].dropna()
            if len(v):
                rd[b.code] = v.tolist()
        twin.update(rd, h)
        e = twin.estimate()
        est.append([e[b.code]["soil_moisture"][0] for b in BLOCKS])
        sd.append([e[b.code]["soil_moisture"][1] for b in BLOCKS])
        ol.append(physics.theta().mean(axis=0))
        raw.append([np.mean(rd[b.code]) if b.code in rd else np.nan for b in BLOCKS])
    # the twin's estimate after hour h's update is the state at the *end* of hour h
    t = truth.reindex(hours + pd.Timedelta(hours=1))[[b.code for b in BLOCKS]].to_numpy()
    t_raw = truth.reindex(hours)[[b.code for b in BLOCKS]].to_numpy()
    est, sd, raw, ol = map(np.array, (est, sd, raw, ol))
    k = 24 * spinup_days
    ok = np.isfinite(t[k:])

    def rmse(x, tt):
        d = x[k:] - tt[k:]
        return float(np.sqrt(np.nanmean(d**2)))

    inside = (np.abs(est[k:] - t[k:]) <= 2 * sd[k:])[ok]
    return {
        "rmse_twin": rmse(est, t),
        "rmse_physics": rmse(ol, t),
        "rmse_probe": rmse(raw, t_raw),
        "coverage_2sd": float(inside.mean()),
        "mean_sd": float(sd[k:].mean()),
        "events": twin.events,
        "stats": dict(twin.stats),
    }


def crop(run_dir: Path, start: str, end: str, score_from: str, use=("counts", "ripeness")) -> dict:
    """The crop filter over a finished run (data/sim/<run>), scored against its truth."""
    from coffwe.sim.truth import TruthStore

    store = TruthStore(run_dir)
    names = (
        "weather_register",
        "blossom_diary",
        "picking_register",
        "crop_counts",
        "ripeness_scouting",
        "coffee_daily",
    )
    return crop_from({n: store.read(n).reset_index() for n in names}, start, end, score_from, use)


def crop_of_estate(
    estate, start: str, end: str, score_from: str, use=("counts", "ripeness")
) -> dict:
    """The same, straight from an Estate in memory (e.g. one the agents picked)."""
    r = estate.crop_records
    frames = {
        "weather_register": pd.DataFrame(r.weather),
        "blossom_diary": pd.DataFrame(r.blossoms),
        "picking_register": pd.DataFrame(r.register),
        "crop_counts": pd.DataFrame(r.counts),
        "ripeness_scouting": pd.DataFrame(r.ripeness),
        "coffee_daily": pd.DataFrame(estate.coffee_rows),
    }
    for f in frames.values():
        f.insert(0, "day", pd.to_datetime(f.pop("day" if "day" in f else "date")))
    return crop_from(frames, start, end, score_from, use)


def crop_from(frames: dict, start: str, end: str, score_from: str, use) -> dict:
    """The crop filter fed the estate's crop records (frames whose first column is the
    day); scored on the cherry hanging (ripe + over-ripe) per block and variety."""
    from coffwe.twin.crop import CropFilter, block_from_mast

    # block temperatures as the live twin gets them: the weather register's mast reading,
    # moved to each block (lapse rate, shade cooling on the radiation normals)
    reg = frames["weather_register"]
    mast = dict(zip(pd.to_datetime(reg.iloc[:, 0]).dt.date, reg.tmean_c, strict=True))
    recs: dict = {}

    def add(name, frame, row):
        for _, r in frame.iterrows():
            day = pd.Timestamp(r.iloc[0]).date()
            recs.setdefault(day, {}).setdefault(name, []).append(row(r))

    unit = lambda r: f"{r.block_code}-{r.variety}"  # noqa: E731
    add("blossoms", frames["blossom_diary"], lambda r: (unit(r), r.opened_pct))
    add("register", frames["picking_register"], lambda r: (unit(r), r.bushes_covered, r.picked_kg))
    if "counts" in use:
        add("counts", frames["crop_counts"], lambda r: (unit(r), r.est_kg_per_bush))
    if "ripeness" in use:
        add(
            "ripeness",
            frames["ripeness_scouting"],
            lambda r: (unit(r), r.green, r.ripe, r.overripe),
        )
    truth = frames["coffee_daily"].copy()
    truth["date"] = pd.to_datetime(truth.iloc[:, 0])
    truth["unit"] = truth.block_code + "-" + truth.variety
    truth = truth.set_index(["date", "unit"])
    f = CropFilter()
    est, sd, tru, rows = [], [], [], []
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    while day < last:
        t = {b.code: block_from_mast(b.code, mast[day], None, day) for b in BLOCKS if day in mast}
        f.run_day(day, t, recs.get(day, {}))
        if day >= date.fromisoformat(score_from):
            e = f.estimate(day)
            for code in f.units:
                key = (pd.Timestamp(day), code)
                if key in truth.index:
                    row = truth.loc[key]
                    tru.append(row.ripe_kg + row.overripe_kg)
                    est.append(e[code]["hanging_kg"][0])
                    sd.append(e[code]["hanging_kg"][1])
                    rows.append(
                        (
                            day,
                            code,
                            est[-1],
                            tru[-1],
                            e[code]["ripe_kg"][0],
                            row.ripe_kg,
                            e[code]["green_kg"][0],
                        )
                    )
        day += timedelta(days=1)
    est, sd, tru = map(np.array, (est, sd, tru))
    return {
        "rmse_kg": float(np.sqrt(np.mean((est - tru) ** 2))),
        "mean_truth_kg": float(tru.mean()),
        "coverage_2sd": float((np.abs(est - tru) <= 2 * sd + 1.0).mean()),
        "bias_kg": float((est - tru).mean()),
        "rows": rows,
    }


def livestock(run_dir: Path, start: str = "2026-11-25", end: str = "2027-05-01") -> dict:
    """Cows and hives over a finished run, from the books; scored against the truth.

    Milk: tomorrow's litres per cow, forecast -- vs 'same as yesterday'.
    Hives: stores and strength each day -- vs 'what the last inspection said'.
    Weight: between the monthly weigh-ins, vs the truth."""
    from coffwe.estate_data import CATTLE
    from coffwe.sim.estate import BLOOM_DAYS
    from coffwe.sim.truth import TruthStore
    from coffwe.twin.livestock import LivestockFilter

    s = TruthStore(run_dir)
    herd = s.read("herd_daily").reset_index()
    milk = s.read("milkings").reset_index().groupby(["day", "cattle_code"])["litres"].sum()
    checks = s.read("cattle_health_events").reset_index().dropna(subset=["weight_kg"])
    weighed = {(r.day.date(), r.cattle_code): r.weight_kg for r in checks.itertuples()}
    rain = s.read("weather_hourly")["rainfall"].groupby(lambda t: t.date()).sum()
    diary = s.read("blossom_diary").reset_index()
    opened = [d.date() for d in diary.day]
    n_units = 15
    harvests = s.read("honey_harvests").reset_index()
    harvested = {}
    for r in harvests.itertuples():
        harvested.setdefault(r.day.date(), {})[r.hive_code] = r.honey_kg
    insp = s.read("hive_inspections").reset_index()
    inspections = {}
    for r in insp.itertuples():
        inspections.setdefault(r.day.date(), []).append((r.hive_code, r.frames, r.stores_kg))
    hives_truth = s.read("hive_daily").reset_index()
    hives_truth = hives_truth.set_index([hives_truth.day.dt.date, "hive_code"])
    specs = {c.code: c for c in CATTLE}

    f = LivestockFilter()
    first_dim = herd.sort_values("date").groupby("cattle_code").first()
    for code, row in first_dim.iterrows():
        spec = specs.get(code)
        breed = getattr(spec, "breed", "jersey_cross") if spec else "jersey_cross"
        born = getattr(spec, "born_on", date(2020, 1, 1)) if spec else row.date.date()
        c = f.cow(code, breed, born)
        if row.days_in_milk:  # the calving date (in the breeding records)
            c.calved_on = row.date.date() - timedelta(days=int(row.days_in_milk))
            c.lactating = True
    m_err, m_naive, w_err, h_err, h_naive, h_cov = [], [], [], [], [], []
    last_seen = {}
    day, last = date.fromisoformat(start), date.fromisoformat(end)
    while day < last:
        today = herd[herd.date == pd.Timestamp(day)]
        for r in today.itertuples():
            if r.cattle_code not in f.cows:
                f.cow(r.cattle_code, "jersey_cross", day)  # a calf born in the run
            c = f.cows[r.cattle_code]
            if r.days_in_milk == 1 or (r.lactating and c.calved_on is None):
                f.calved(r.cattle_code, day - timedelta(days=int(r.days_in_milk) - 1))
            if not r.lactating:
                f.dried_off(r.cattle_code)
        # forecast today's milk before seeing it
        for code, c in f.cows.items():
            got = milk.get((pd.Timestamp(day), code))
            if got is not None and c.lactating:
                exp, _ = c.expected_litres(day)
                y = milk.get((pd.Timestamp(day - timedelta(days=1)), code))
                if exp > 0 and y is not None:
                    m_err.append(exp - got)
                    m_naive.append(y - got)
        f.milk_day(
            day,
            {
                code: float(milk[(pd.Timestamp(day), code)])
                for code in f.cows
                if (pd.Timestamp(day), code) in milk.index
            },
        )
        f.weight_day(day, {code: w for (d, code), w in weighed.items() if d == day})
        for r in today.itertuples():
            c = f.cows.get(r.cattle_code)
            if c and c.weight is not None and (day, r.cattle_code) not in weighed:
                w_err.append(c.weight - r.weight_kg)
        bloom = min(sum(1 for o in opened if 0 <= (day - o).days < BLOOM_DAYS) / n_units, 1.0)
        f.hive_day(day, float(rain.get(day, 0.0)), bloom, harvested.get(day, {}))
        for hive, frames, stores in inspections.get(day, []):
            f.inspect(hive, frames, stores)
            last_seen[hive] = (frames, stores)
        for hive, h in f.hives.items():
            if (day, hive) in hives_truth.index and hive in last_seen:
                t = hives_truth.loc[(day, hive)]
                h_err.append((h.stores.mean() - t.stores_kg, h.strength.mean() - t.strength_frames))
                h_naive.append(
                    (last_seen[hive][1] - t.stores_kg, last_seen[hive][0] - t.strength_frames)
                )
                h_cov.append(abs(h.stores.mean() - t.stores_kg) <= 2 * h.stores.std() + 0.05)
        day += timedelta(days=1)

    def rmse(x):
        return float(np.sqrt(np.mean(np.square(x)))) if len(x) else float("nan")

    he, hn = np.array(h_err), np.array(h_naive)
    return {
        "milk_rmse_l": rmse(m_err),
        "milk_naive_rmse_l": rmse(m_naive),
        "weight_rmse_kg": rmse(w_err),
        "stores_rmse_kg": rmse(he[:, 0]),
        "stores_naive_rmse_kg": rmse(hn[:, 0]),
        "strength_rmse": rmse(he[:, 1]),
        "strength_naive_rmse": rmse(hn[:, 1]),
        "stores_coverage_2sd": float(np.mean(h_cov)),
        "milk_drops": [e for e in f.events if e["kind"] == "milk drop"],
    }


# --- M5: a fault trial for the diagnosis ---------------------------------------------------

TRIAL_FAULTS = [  # (day, fault, station, sensor, rate, expected alert kind, repair job)
    (4, "stuck", "FS-B3", "FS-B3-soil_moisture", 0.0, "stuck", "replace"),
    (7, "drift", "FS-B5", "FS-B5-soil_moisture", 0.012, "drift", "recalibrate"),
    (10, "drift", "FS-B7", "FS-B7-air_temperature", 0.8, "drift", "recalibrate"),
    (13, "clog", "WX-CORE", "WX-CORE-rainfall", 0.0, "clogged", "clean"),
    (16, "battery", "FS-B9", None, 0.0, "battery failing", "battery"),
    (19, "radio", "FS-B2", None, 0.0, "radio fault", "radio"),
]
REPAIR_AFTER_DAYS = 6


def diagnosis_trial(
    run_dir: Path, start: str = "2026-04-01", days: int = 32, seed: int = 9, faults=TRIAL_FAULTS
) -> dict:
    """Truth from a finished run -> the live devices (with faults injected on a schedule and
    repaired REPAIR_AFTER_DAYS later) -> only what's delivered -> the diagnoser (and the
    soil filter, for the model-based probe check). Scores each fault: caught? how fast?
    cleared after the repair? -- and counts false alarms on healthy equipment."""
    from coffwe.feed.live_devices import STEP, LiveDevices
    from coffwe.twin.diagnosis import Diagnoser, Reading

    src = ParquetTruthSource(run_dir)
    refs = {s.code: s for s in src.sensors()}
    t0 = pd.Timestamp(start, tz="Asia/Kolkata")
    times = pd.date_range(t0, periods=days * 96, freq="15min")
    series = {
        c: src.series(r).reindex(times).ffill().fillna(0.0).to_numpy() for c, r in refs.items()
    }
    dev, diag, soil = LiveDevices(seed), Diagnoser(), SoilWaterFilter(seed=1)
    inbox: list = []  # (delivered_at, message)
    alerts: list = []
    natural: set = set()  # natural faults the devices made (from the answer key)
    jobs_due = {}
    for k, t in enumerate(times):
        tt = t.to_pydatetime()
        day = k // 96
        if k % 96 == 0:
            for f in faults:
                if f[0] == day:
                    dev.inject(f[1], f[2], f[3], f[4])
                    jobs_due[day + REPAIR_AFTER_DAYS] = jobs_due.get(
                        day + REPAIR_AFTER_DAYS, []
                    ) + [f]
        truth = {c: float(v[k]) for c, v in series.items()}
        msgs, labels, status = dev.step(
            tt, truth, truth["WX-CORE-rainfall"] * 4, truth["WX-CORE-solar_radiation"]
        )
        natural |= {
            (f"sensor:{lb['sensor_code']}", lb["fault"])
            for lb in labels
            if lb["fault"] in ("stuck", "spike")
        }
        inbox += [(m["delivered_at"], m) for m in msgs]
        statuses = [(st, state, tt) for st, state in status]
        jobs = []
        if k % 96 == 40 and day in jobs_due:  # the technician comes at 10:00
            for f in jobs_due.pop(day):
                status += dev.repair(f[6], f[2], f[3])
                jobs.append({"station": f[2], "sensor": f[3], "job": f[6]})
        if k % 4 == 3 or jobs or statuses:  # the twin looks once an hour
            now = tt + STEP
            arrived = [m for d, m in inbox if d <= now]
            inbox = [(d, m) for d, m in inbox if d > now]
            rs = [
                Reading(
                    m["sensor_code"],
                    m["station_code"],
                    m["measurement"],
                    m["measured_at"],
                    m["delivered_at"],
                    float(m["value"]),
                    m.get("battery_v"),
                )
                for m in arrived
            ]
            diag.observe(now, rs, statuses, jobs)
            if k % 4 == 3:  # the soil filter's hour: mast weather + trusted probes
                hour = [r for r in rs if tt - timedelta(minutes=45) <= r.measured_at <= tt]
                q = diag.quarantined()
                wx = {"rainfall": sum(r.value for r in hour if r.sensor == "WX-CORE-rainfall")}
                for m_, default in (
                    ("air_temperature", 20.0),
                    ("relative_humidity", 80.0),
                    ("solar_radiation", 0.0),
                    ("barometric_pressure", 875.0),
                ):
                    v = [r.value for r in hour if r.sensor == f"WX-CORE-{m_}"]
                    wx[m_] = float(np.mean(v)) if v else default
                probes = {}
                for r in hour:
                    if r.measurement == "soil_moisture" and r.sensor not in q:
                        probes.setdefault(r.station.split("-")[1], []).append(r.value)
                soil.predict(wx)
                soil.update(probes)
                for j in jobs:  # a recalibrated / new probe: forget its old bias
                    if (
                        j["sensor"]
                        and j["sensor"].endswith("soil_moisture")
                        and j["job"] in ("recalibrate", "replace")
                    ):
                        soil.reset_bias(j["sensor"].split("-")[1])
                diag.probe_biases(now, {b: v["probe_bias"] for b, v in soil.estimate().items()})
            alerts += [a for a in diag.pending_writes() if a not in alerts]
    out = {"faults": [], "false_alarms": [], "natural_caught": []}
    injected = {(f"sensor:{f[3]}" if f[3] else f"station:{f[2]}", f[5]) for f in faults}
    for f in faults:
        entity = f"sensor:{f[3]}" if f[3] else f"station:{f[2]}"
        began = times[f[0] * 96].to_pydatetime()
        repaired = times[min((f[0] + REPAIR_AFTER_DAYS) * 96 + 40, len(times) - 1)].to_pydatetime()
        hits = [a for a in alerts if a.key == (entity, f[5]) and a.raised_at >= began]
        first = min((a.raised_at for a in hits), default=None)
        cleared = any(a.resolved_at and a.resolved_at >= repaired for a in hits)
        out["faults"].append(
            {
                "fault": f[1],
                "where": f[3] or f[2],
                "caught": first is not None,
                "delay_h": round((first - began).total_seconds() / 3600, 1) if first else None,
                "cleared_after_repair": cleared,
            }
        )
    for a in alerts:
        if a.key[1] in ("spike", "silent") or a.key in injected:
            continue
        if a.key in natural:  # a real (natural) fault, rightly caught
            out["natural_caught"].append(a.key)
            continue
        if any(a.key[0] == e for e, _ in injected) and a.key[1] in ("browned out",):
            continue  # (the failing battery's brownout is the same fault, later)
        out["false_alarms"].append((a.key, a.evidence))
    return out
