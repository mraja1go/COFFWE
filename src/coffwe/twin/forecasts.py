"""The twin's forecasts (Phase 4 M6b): the models trained in M6a/M6b, run every night on
the live estate's own data.

Each night, once a day's records are in, the twin builds each model's inputs exactly as
the training data was built -- from what the estate knows (the readings, the twin's own
estimates, the books, the district forecast) -- and writes what the models say into
`twin_forecasts`:

  weather     tomorrow .. 7 days: max / min temperature, chance of rain, rain amount
  soil        each field-station block's soil water 1-7 days ahead
  pests       chance rust (Arabica) or the borer crosses its threshold within 4 weeks
  picking     the cherry that ripens in each of the next 4 weeks, per block and variety
  yield       the season's harvest per block and variety (after 1 June / 16 October)
  machines    chance each working machine breaks down within 30 days
  drying      when each coffee batch on the yard will be dry
  milk        each milking cow's litres a day over the next week
  hives       each hive's honey stores two weeks after its last inspection

Ranges come from each model's errors on the seasons it never saw (+-2 RMSE, ~95%).
Forecasts that call for action become alerts (pest risk, soil drying ahead, picking crew
short, machine failure risk); and every hour the learned fault detector gives a second
opinion on the sensors -- a note only, M5's rules stay in charge.

The models are files (data/ml/models, from `python -m coffwe.ml train`): with none there,
the twin simply makes no forecasts.
"""

import copy
import json
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from coffwe.estate_data import BLOCKS, SEASONAL_PICKERS
from coffwe.sim.harvest import ATTENDANCE, PICK_RATE_KG_PER_DAY
from coffwe.sim.soil import SOIL_TYPES
from coffwe.twin.alerts import AlertBook

MODELS = Path("data/ml/models")
METRICS = Path("data/ml/metrics.json")
IST = "Asia/Kolkata"
BLOCK = {b.code: b for b in BLOCKS}
RISK_ALERT = 0.5  # pest risk worth acting on
MACHINE_ALERT = 0.10  # ~7x the base rate (1.5% a month): the riskiest ~5% of machine-weeks
DRY_AVAILABLE = 0.15  # available water under which the bushes are stressed
FAULT_NOTE = 0.5  # learned detector's probability for a second-opinion note
PICKING_DAYS = 6


def _doy(d: date) -> tuple[float, float]:
    x = 2 * math.pi * d.timetuple().tm_yday / 365.25
    return math.sin(x), math.cos(x)


# --- the models -------------------------------------------------------------------------------


class ModelBank:
    """The trained models and their test errors (for the ranges)."""

    def __init__(self, root: Path = MODELS, metrics: Path = METRICS) -> None:
        import joblib

        self.models = {p.stem: joblib.load(p) for p in sorted(root.glob("*.joblib"))}
        self.metrics = json.loads(metrics.read_text()) if metrics.exists() else {}

    def __contains__(self, name: str) -> bool:
        return name in self.models

    def predict(self, name: str, x: pd.DataFrame) -> np.ndarray:
        m = self.models[name]
        x = x.reindex(columns=m["features"]).astype(float)
        if m["kind"] == "reg":
            p = m["model"].predict(x)
            if m.get("offset"):
                p = p + x[m["offset"]].to_numpy()
            return p
        return m["model"].predict_proba(x)[:, 1]

    def rmse(self, name: str, lead: int | None = None) -> float:
        r = self.metrics.get(name, {})
        if lead is not None:
            for x in r.get("by_lead", []):
                if x["lead"] == lead:
                    return float(x["model"])
        best = next((x for x in r.get("rows", []) if x["model"] == r.get("best")), {})
        return float(best.get("rmse") or 0.0)


# --- what the estate knows, from Postgres --------------------------------------------------------


def mast_days(c: psycopg.Connection, d0: date, d1: date) -> pd.DataFrame:
    """The mast as observed, per day (IST) in [d0, d1]: what the training data's obs_* are."""
    rows = c.execute(
        "SELECT (r.measured_at AT TIME ZONE %s)::date AS d, s.measurement,"
        " sum(r.value), max(r.value), min(r.value), avg(r.value) FROM sensor_readings r"
        " JOIN sensors s ON s.id = r.sensor_id WHERE s.code LIKE 'WX-CORE-%%'"
        " AND r.measured_at >= %s AND r.measured_at < %s GROUP BY 1, 2",
        (IST, _t(d0), _t(d1 + timedelta(days=1))),
    ).fetchall()
    days = pd.date_range(d0, d1).date
    m = pd.DataFrame(index=pd.Index(days, name="day"))
    if rows:
        f = pd.DataFrame(rows, columns=["day", "m", "sum", "max", "min", "avg"]).set_index(
            ["day", "m"]
        )

        def col(meas, how):
            return f.xs(meas, level="m")[how].astype(float) if meas in f.index.levels[1] else None

        for name, meas, how in (
            ("obs_rain", "rainfall", "sum"),
            ("obs_tmax", "air_temperature", "max"),
            ("obs_tmin", "air_temperature", "min"),
            ("obs_tmean", "air_temperature", "avg"),
            ("obs_rh", "relative_humidity", "avg"),
            ("obs_solar", "solar_radiation", "avg"),
            ("obs_pressure", "barometric_pressure", "avg"),
        ):
            s = col(meas, how)
            m[name] = s.reindex(days).to_numpy() if s is not None else np.nan
    for name in (
        "obs_rain",
        "obs_tmax",
        "obs_tmin",
        "obs_tmean",
        "obs_rh",
        "obs_solar",
        "obs_pressure",
    ):
        if name not in m:
            m[name] = np.nan
    m["obs_dpressure"] = m.obs_pressure.diff()
    m["obs_rain_3d"] = m.obs_rain.rolling(3, min_periods=1).sum()
    m["obs_rain_7d"] = m.obs_rain.rolling(7, min_periods=1).sum()
    return m


def station_days(c: psycopg.Connection, d0: date, d1: date) -> pd.DataFrame:
    """The field stations as observed, per day and block."""
    rows = c.execute(
        "SELECT (r.measured_at AT TIME ZONE %s)::date, split_part(s.code, '-', 2), s.measurement,"
        " avg(r.value), count(*) FILTER (WHERE r.value >= 50) FROM sensor_readings r"
        " JOIN sensors s ON s.id = r.sensor_id WHERE s.code LIKE 'FS-%%'"
        " AND r.measured_at >= %s AND r.measured_at < %s GROUP BY 1, 2, 3",
        (IST, _t(d0), _t(d1 + timedelta(days=1))),
    ).fetchall()
    if not rows:
        return pd.DataFrame(columns=["day", "block", "fs_temp", "fs_rh", "probe_sm", "leafwet_h"])
    f = pd.DataFrame(rows, columns=["day", "block", "m", "avg", "wet"])
    out = f.pivot_table(index=["day", "block"], columns="m", values="avg")
    out = out.rename(
        columns={
            "air_temperature": "fs_temp",
            "relative_humidity": "fs_rh",
            "soil_moisture": "probe_sm",
        }
    )
    wet = f[f.m == "leaf_wetness"].set_index(["day", "block"]).wet / 4
    out["leafwet_h"] = wet
    return out.reset_index()


def management(c: psycopg.Connection) -> dict:
    """How the estate is being run (the active standing rules): known to the estate."""
    from coffwe.sim.policy import DEFAULTS

    pol = dict(DEFAULTS)
    for (params,) in c.execute(
        "SELECT params FROM control_log WHERE kind = 'policy' AND status = 'active'"
        " ORDER BY control_id"
    ):
        pol |= params or {}
    return {
        "ipm": float(bool(pol.get("ipm", True))),
        "irrigates": float(bool(pol.get("dry_irrigation", True))),
        "fert_scale": 1.0,
    }


def _t(d: date) -> datetime:
    from coffwe.sim.estate import IST_ZONE

    return datetime.combine(d, datetime.min.time(), tzinfo=IST_ZONE)


def regional(c: psycopg.Connection, day: date) -> pd.DataFrame:
    rows = c.execute(
        "SELECT target_day, lead_days, rain_mm, rain_chance, tmax_c, tmin_c, rh_pct, wind_ms"
        " FROM regional_forecasts WHERE issued_on = %s ORDER BY lead_days",
        (day,),
    ).fetchall()
    return pd.DataFrame(
        rows,
        columns=[
            "target_day",
            "lead_days",
            "rain_mm",
            "rain_chance",
            "tmax_c",
            "tmin_c",
            "rh_pct",
            "wind_ms",
        ],
    )


# --- the alerts forecasts raise -------------------------------------------------------------------


@dataclass
class ForecastAlerts(AlertBook):
    pass


# --- the second opinion on sensors (hourly) -------------------------------------------------------


@dataclass
class SecondOpinion:
    """Feeds each continuous sensor's readings to the learned stuck/spike detector, one
    reading behind (it needs the next reading, as M5's spike rule does)."""

    hist: dict = field(default_factory=dict)  # sensor -> deque of (measured_at, value)

    MEAS = {"soil_moisture": 0, "air_temperature": 1, "relative_humidity": 2, "solar_radiation": 3}
    LIMITS = {
        "soil_moisture": (0.0, np.inf),
        "relative_humidity": (0.0, 100.0),
        "solar_radiation": (0.0, np.inf),
        "air_temperature": (-99.0, np.inf),
    }

    def features(self, rows) -> pd.DataFrame:
        """rows: (sensor, measurement, measured_at, value), any order. Returns a feature row
        for each reading that now has a successor."""
        peers: dict = {}
        for _sensor, meas, at, v in rows:
            if meas in self.MEAS:
                peers.setdefault((meas, at), []).append(v)
        out = []
        for sensor, meas, at, v in sorted(rows, key=lambda r: (r[0], r[2])):
            if meas not in self.MEAS:
                continue
            h = self.hist.setdefault(sensor, deque(maxlen=10))
            h.append((at, float(v)))
            if len(h) < 3:
                continue
            (_, v_prev), (t0, v0), (_, v_next) = h[-3], h[-2], h[-1]
            run = 1
            vals = [x for _, x in h][:-1]
            for x in reversed(vals[:-1]):
                if x != v0:
                    break
                run += 1
            lo, hi = self.LIMITS[meas]
            ps = peers.get((meas, t0))
            out.append(
                {
                    "sensor": sensor,
                    "measured_at": t0,
                    "meas": self.MEAS[meas],
                    "value": v0,
                    "d_prev": v0 - v_prev,
                    "d_next": v_next - v0,
                    "run": run,
                    "roll_sd": float(np.std(vals[-8:], ddof=1)) if len(vals) >= 2 else np.nan,
                    "d_peers": v0 - float(np.median(ps)) if ps else 0.0,
                    "at_limit": float(v0 <= lo or v0 >= hi),
                }
            )
        return pd.DataFrame(out)


# --- the forecaster ----------------------------------------------------------------------------


@dataclass
class Forecaster:
    alerts: ForecastAlerts = field(default_factory=ForecastAlerts)
    opinion: SecondOpinion = field(default_factory=SecondOpinion)
    status: dict = field(default_factory=dict)  # model -> "ok" / why not

    def bank(self) -> ModelBank | None:
        b = getattr(self, "_bank", None)
        if b is None and MODELS.exists():
            try:
                b = self._bank = ModelBank()
            except Exception as e:  # (a model file from another sklearn version...)
                self.status["models"] = f"could not load: {e}"
                return None
        return b if b is not None and b.models else None

    def __getstate__(self):  # (the models aren't part of the twin's saved state)
        return {k: v for k, v in self.__dict__.items() if k != "_bank"}

    # -- the night's run ----------------------------------------------------------------------

    def daily(self, c: psycopg.Connection, day: date, soil, crop, now: datetime) -> int:
        bank = self.bank()
        if bank is None:
            self.status["models"] = "no trained models (python -m coffwe.ml train)"
            return 0
        mast = mast_days(c, day - timedelta(days=40), day)
        fs = station_days(c, day - timedelta(days=14), day)
        fc = regional(c, day)
        mg = management(c)
        rows: list[dict] = []
        steps = (
            ("weather", lambda: self._weather(bank, day, mast, fc)),
            ("soil", lambda: self._soil(bank, day, mast, fs, fc, soil, mg)),
            ("pests", lambda: self._pests(c, bank, day, mast, fs, mg)),
            ("picking", lambda: self._picking(c, bank, day, crop, fc)),
            ("yield", lambda: self._yield(c, bank, day, crop, mg)),
            ("machines", lambda: self._machines(c, bank, day)),
            ("drying", lambda: self._drying(c, bank, day)),
            ("milk", lambda: self._milk(c, bank, day)),
            ("hives", lambda: self._hives(c, bank, day, mast)),
        )
        for name, step in steps:
            try:
                got = step()
                rows += got
                self.status[name] = f"ok ({len(got)})"
            except Exception as e:  # one model's trouble shouldn't stop the others
                self.status[name] = f"{type(e).__name__}: {e}"
        c.execute(
            "DELETE FROM twin_forecasts WHERE made_on = %s AND model <> 'fault_second_opinion'",
            (day,),
        )
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_forecasts (made_on, model, entity, target_day, value, lo, hi,"
                " detail) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (
                        day,
                        r["model"],
                        r["entity"],
                        r["target_day"],
                        float(r["value"]),
                        _f(r.get("lo")),
                        _f(r.get("hi")),
                        json.dumps(r.get("detail") or {}, default=str),
                    )
                    for r in rows
                ],
            )
        self._alerts(rows, day, now)
        return len(rows)

    @staticmethod
    def _row(model, entity, target, value, sd=None, **detail) -> dict:
        r = {
            "model": model,
            "entity": entity,
            "target_day": target,
            "value": float(value),
            "detail": detail,
        }
        if sd:
            r["lo"], r["hi"] = float(value) - 2 * sd, float(value) + 2 * sd
        return r

    # -- weather ---------------------------------------------------------------------------------

    def _weather(self, bank, day, mast, fc) -> list[dict]:
        if fc.empty:
            return []
        x = fc.copy()
        today = mast.loc[day] if day in mast.index else pd.Series(dtype=float)
        for k in (
            "obs_tmax",
            "obs_tmin",
            "obs_rh",
            "obs_rain",
            "obs_rain_3d",
            "obs_pressure",
            "obs_dpressure",
        ):
            x[k] = today.get(k, np.nan)
        x["doy_sin"], x["doy_cos"] = zip(*[_doy(d) for d in x.target_day], strict=True)
        out = []
        preds = {
            n: bank.predict(n, x)
            for n in ("weather_tmax", "weather_tmin", "weather_wet_day", "weather_rain_mm")
            if n in bank
        }
        for i, r in enumerate(x.itertuples()):
            lead = int(r.lead_days)
            raw = {
                "tmax_c": r.tmax_c,
                "tmin_c": r.tmin_c,
                "rain_mm": r.rain_mm,
                "rain_chance": r.rain_chance,
            }
            for n, p in preds.items():
                v = max(0.0, p[i]) if n == "weather_rain_mm" else p[i]
                sd = bank.rmse(n, lead) if n != "weather_wet_day" else None
                out.append(self._row(n, "estate", r.target_day, v, sd, lead=lead, district=raw))
        return out

    # -- soil water ------------------------------------------------------------------------------

    def _soil(self, bank, day, mast, fs, fc, soil, mg) -> list[dict]:
        if "soil_moisture" not in bank or fc.empty:
            return []
        est = soil.estimate()
        today = mast.loc[day]
        st = fs[fs.day == day].set_index("block") if len(fs) else pd.DataFrame()
        rows = []
        rain = fc.set_index("lead_days").rain_mm.cumsum()
        pop = fc.set_index("lead_days").rain_chance
        for code, e in est.items():
            b = BLOCK[code]
            s = SOIL_TYPES[b.soil]
            base = {
                "twin_sm": e["soil_moisture"][0],
                "twin_sm_sd": e["soil_moisture"][1],
                "twin_avail": e["available_water"][0],
                "probe_bias": e["probe_bias"][0],
                "probe_sm": st.probe_sm.get(code, np.nan) if "probe_sm" in st else np.nan,
                "fs_rh": st.fs_rh.get(code, np.nan) if "fs_rh" in st else np.nan,
                **{
                    k: today.get(k, np.nan)
                    for k in (
                        "obs_rain",
                        "obs_rain_3d",
                        "obs_rain_7d",
                        "obs_tmax",
                        "obs_rh",
                        "obs_solar",
                    )
                },
                "fc": s.field_capacity,
                "wp": s.wilting_point,
                "shade": b.shade_pct / 100,
                "steep": float(b.slope == "steep"),
                "irrigates": mg["irrigates"],
            }
            base["doy_sin"], base["doy_cos"] = _doy(day)
            for k in range(1, 8):
                rows.append(
                    base
                    | {
                        "block": code,
                        "lead": k,
                        "fc_rain": rain.get(k, np.nan),
                        "fc_pop": pop.loc[1:k].mean(),
                    }
                )
        x = pd.DataFrame(rows)
        p = bank.predict("soil_moisture", x)
        out = []
        for r, v in zip(x.itertuples(), p, strict=True):
            avail = (v - r.wp) / (r.fc - r.wp)
            out.append(
                self._row(
                    "soil_moisture",
                    f"block:{r.block}",
                    day + timedelta(days=r.lead),
                    v,
                    bank.rmse("soil_moisture", r.lead),
                    lead=r.lead,
                    available=round(float(avail), 3),
                    now=round(r.twin_sm, 4),
                )
            )
        return out

    # -- pests -----------------------------------------------------------------------------------

    def _pests(self, c, bank, day, mast, fs, mg) -> list[dict]:
        d14 = day - timedelta(days=14)
        scout = pd.DataFrame(
            c.execute(
                "SELECT split_part(tag, '-', 1), split_part(tag, '-', 2), rust_class, bored_of_30"
                " FROM plant_observations WHERE day > %s AND day <= %s"
                " AND source = 'person'",  # (the models learned from people's sample, M8)
                (d14, day),
            ).fetchall(),
            columns=["block", "variety", "rust", "bored"],
        )
        traps = dict(
            (b, (catch, n))
            for b, catch, n in c.execute(
                "SELECT b.code, sum(t.catch), max(t.traps) FROM trap_counts t JOIN blocks b"
                " ON b.id = t.block_id WHERE t.counted_on > %s AND t.counted_on <= %s GROUP BY 1",
                (d14, day),
            )
        )
        sprays = {}
        for b, action, last in c.execute(
            "SELECT b.code, t.action, max(t.done_on) FROM ipm_log t JOIN blocks b"
            " ON b.id = t.block_id WHERE t.done_on <= %s GROUP BY 1, 2",
            (day,),
        ):
            sprays[(b, action)] = last
        rain14 = mast.obs_rain.loc[d14 + timedelta(days=1) : day].sum()
        rows = []
        for b in BLOCKS:
            f = fs[fs.block == b.code] if len(fs) else pd.DataFrame()
            if f.empty:
                continue
            f = f.sort_values("day")
            ok = (f.fs_temp >= 18) & (f.fs_temp <= 28)
            warm = f.leafwet_h.where(ok, 0.0)
            for v in ("AR", "RB"):
                if not b.plantings.get(v):
                    continue
                sc = scout[(scout.block == b.code) & (scout.variety == v)]
                graded, bored = sc.rust.dropna(), sc.bored.dropna() / 30
                catch, n = traps.get(b.code, (0, 1))

                def since(word, b=b):
                    days = [d for (bb, a), d in sprays.items() if bb == b.code and word in a]
                    return (day - max(days)).days if days else 365

                x = {
                    "block": b.code,
                    "variety": v,
                    "warmwet_7d": warm.tail(7).sum(),
                    "warmwet_14d": warm.sum(),
                    "leafwet_14d": f.leafwet_h.sum(),
                    "fs_temp_14d": f.fs_temp.mean(),
                    "rain_14d": rain14,
                    "scout_rust_share": (graded >= 2).mean() if len(graded) else np.nan,
                    "scout_rust_mean": graded.mean() if len(graded) else np.nan,
                    "scout_bored": bored.mean() if len(bored) else np.nan,
                    "traps_14d": float(catch or 0) / max(n or 1, 1),
                    "days_since_bordeaux": since("bordeaux"),
                    "days_since_beauveria": since("beauveria"),
                    "arabica": float(v == "AR"),
                    "shade": b.shade_pct / 100,
                    "ipm": mg["ipm"],
                }
                x["doy_sin"], x["doy_cos"] = _doy(day)
                rows.append(x)
        if not rows:
            return []
        x = pd.DataFrame(rows)
        out = []
        for name, sel in (("borer_risk", x.index == x.index), ("rust_risk", x.arabica == 1)):
            if name not in bank or not sel.any():
                continue
            xs = x[sel]
            for r, p in zip(xs.itertuples(), bank.predict(name, xs), strict=True):
                out.append(
                    self._row(
                        name,
                        f"crop:{r.block}-{r.variety}",
                        day + timedelta(days=28),
                        p,
                        warm_wet_hours_7d=round(float(r.warmwet_7d), 1),
                        scouted=None
                        if pd.isna(r.scout_rust_share if name == "rust_risk" else r.scout_bored)
                        else round(
                            float(r.scout_rust_share if name == "rust_risk" else r.scout_bored), 3
                        ),
                    )
                )
        return out

    # -- picking load ------------------------------------------------------------------------------

    def _picking(self, c, bank, day, crop, fc) -> list[dict]:
        from coffwe.twin.crop import normal_tmean

        if (
            "picking_load" not in bank
            or not (day.month >= 10 or day.month <= 3)
            or crop.day is None
        ):
            return []
        scout = {}
        for b, v, g, r, o, d in c.execute(
            "SELECT DISTINCT ON (b.code, t.variety) b.code, t.variety, t.green, t.ripe, t.overripe,"
            " t.scouted_on FROM ripeness_counts t JOIN blocks b ON b.id = t.block_id"
            " WHERE t.scouted_on <= %s ORDER BY b.code, t.variety, t.scouted_on DESC",
            (day,),
        ):
            scout[f"{b}-{v}"] = (g, r, o, d)
        tmax = float(fc.tmax_c.mean()) if len(fc) else np.nan
        rows = []
        for code, u in crop.units.items():
            e = u.estimate(day)
            proj = copy.deepcopy(u)
            g0 = proj.green(day).mean()
            weeks = []
            for k in range(1, 5):
                for j in range(7):
                    x = day + timedelta(days=7 * (k - 1) + j + 1)
                    proj.step(x, normal_tmean(u.block, x))
                g1 = proj.green(day + timedelta(days=7 * k)).mean()
                weeks.append(max(0.0, float(g0 - g1)))
                g0 = g1
            g, r, o, d = scout.get(code, (0, 0, 0, None))
            n = g + r + o
            blk, var = code.split("-")
            for k in range(1, 5):
                row = {f"twin_{a}": v[0] for a, v in e.items()} | {
                    f"twin_{a}_sd": v[1] for a, v in e.items()
                }
                row |= {
                    "unit": code,
                    "week": k,
                    "proj": weeks[k - 1],
                    "scout_ripe": r / n if n else np.nan,
                    "scout_green": g / n if n else np.nan,
                    "scout_age_d": (day - d).days if d else np.nan,
                    "fc_tmax": tmax,
                    "arabica": float(var == "AR"),
                    "plants": BLOCK[blk].plantings[var],
                }
                row["doy_sin"], row["doy_cos"] = _doy(day)
                rows.append(row)
        x = pd.DataFrame(rows)
        p = np.maximum(bank.predict("picking_load", x), 0)
        return [
            self._row(
                "picking_load",
                f"crop:{r.unit}",
                day + timedelta(days=7 * r.week),
                v,
                bank.rmse("picking_load", r.week),
                week=r.week,
                twin_projection=round(r.proj, 1),
            )
            for r, v in zip(x.itertuples(), p, strict=True)
        ]

    # -- yield ------------------------------------------------------------------------------------

    def _yield(self, c, bank, day, crop, mg) -> list[dict]:
        if day.month >= 6:
            year = day.year
        elif day.month <= 4:
            year = day.year - 1
        else:
            return []  # (May: the season's over, the next not yet blossomed)
        asof, name = (
            (date(year, 10, 16), "yield_oct")
            if day >= date(year, 10, 16) or day.month <= 4
            else (date(year, 6, 1), "yield_jun")
        )
        if name not in bank or crop.day is None:
            return []
        rain = mast_days(c, date(year, 1, 1), min(asof, day)).obs_rain
        bl = pd.DataFrame(
            c.execute(
                "SELECT b.code, t.variety, t.opened_on, t.opened_pct"
                " FROM blossom_records t JOIN blocks b"
                " ON b.id = t.block_id WHERE t.opened_on >= %s AND t.opened_on < %s",
                (date(year, 1, 1), date(year, 6, 1)),
            ).fetchall(),
            columns=["block", "variety", "day", "pct"],
        )
        counts = {
            (b, v): k
            for b, v, k in c.execute(
                "SELECT DISTINCT ON (b.code, t.variety) b.code, t.variety, t.est_kg_per_bush"
                " FROM crop_counts t"
                " JOIN blocks b ON b.id = t.block_id WHERE t.counted_on <= %s AND t.counted_on > %s"
                " ORDER BY b.code, t.variety, t.counted_on DESC",
                (asof, asof - timedelta(days=30)),
            )
        }
        tests = {
            b: (n, k, ph)
            for b, n, k, ph in c.execute(
                "SELECT DISTINCT ON (b.code) b.code, t.n_kg_ha, t.k_kg_ha, t.ph FROM soil_tests t"
                " JOIN blocks b ON b.id = t.block_id WHERE t.tested_on <= %s"
                " ORDER BY b.code, t.tested_on DESC",
                (asof,),
            )
        }
        est = crop.estimate(day)
        rows = []
        for b in BLOCKS:
            for v in ("AR", "RB"):
                plants = b.plantings.get(v)
                if not plants:
                    continue
                g = bl[(bl.block == b.code) & (bl.variety == v)]
                n, k, ph = tests.get(b.code, (np.nan, np.nan, np.nan))
                e = est.get(f"{b.code}-{v}", {}).get("season_left_kg", (np.nan, np.nan))
                rows.append(
                    {
                        "unit": f"{b.code}-{v}",
                        "plants": plants,
                        "arabica": float(v == "AR"),
                        "shade": b.shade_pct / 100,
                        "elev": (b.elevation_min_m + b.elevation_max_m) / 2,
                        "blossom_events": len(g),
                        "blossom_pct": g.pct.sum(),
                        "first_blossom_doy": min(g.day).timetuple().tm_yday if len(g) else np.nan,
                        "rain_jan_may": rain.iloc[:151].sum(),
                        "rain_to_date": rain.sum(),
                        "dry_days_mar_may": int((rain.iloc[59:151] < 1).sum()),
                        "count_kg_per_bush": counts.get((b.code, v), np.nan),
                        "soil_n": n,
                        "soil_k": k,
                        "soil_ph": ph,
                        **mg,
                        "twin_crop_per_plant": e[0] / plants,
                        "twin_crop_sd_per_plant": e[1] / plants,
                    }
                )
        x = pd.DataFrame(rows)
        p = bank.predict(name, x)
        sd = bank.rmse(name)
        end = date(year + 1, 5, 1)
        return [
            self._row(
                name,
                f"crop:{r.unit}",
                end,
                v * r.plants,
                sd * r.plants,
                per_plant=round(float(v), 3),
                twin_kg=round(r.twin_crop_per_plant * r.plants, 1),
                asof=asof.isoformat(),
            )
            for r, v in zip(x.itertuples(), p, strict=True)
        ]

    # -- machines ---------------------------------------------------------------------------------

    def _machines(self, c, bank, day) -> list[dict]:
        if "machine_failure" not in bank:
            return []
        t = _t(day + timedelta(days=1))
        now = c.execute(
            "SELECT DISTINCT ON (entity) entity, status, detail FROM entity_state WHERE entity LIKE"
            " 'asset:%%' AND time < %s AND time > %s ORDER BY entity, time DESC",
            (t, t - timedelta(days=3)),
        ).fetchall()
        ago = dict(
            (e, d)
            for e, d in c.execute(
                "SELECT DISTINCT ON (entity) entity, detail FROM entity_state"
                " WHERE entity LIKE 'asset:%%'"
                " AND time < %s AND time > %s ORDER BY entity, time DESC",
                (t - timedelta(days=30), t - timedelta(days=33)),
            )
        )
        ev = {}
        for code, kind, last in c.execute(
            "SELECT a.code, e.event_type, max(e.occurred_on) FROM asset_events e JOIN assets a"
            " ON a.id = e.asset_id WHERE e.occurred_on <= %s GROUP BY 1, 2",
            (day,),
        ):
            ev[(code, kind)] = last
        kinds = sorted({e.split(":")[1].split("-")[0] for e, _, _ in now})  # (as in training)
        rows = []
        for entity, status, detail in now:
            if status == "faulty":
                continue
            code = entity.split(":", 1)[1]
            d = detail or {}
            usage = float(d.get("usage_since_service") or 0)
            before = (ago.get(entity) or {}).get("usage_since_service")
            used = usage - before if before is not None and usage >= before else usage
            ls, lf = ev.get((code, "maintenance")), ev.get((code, "failure"))
            kind = code.split("-")[0]
            rows.append(
                {
                    "asset": code,
                    "wear": float(d.get("wear_pct") or 0),
                    "usage": usage,
                    "usage_30d": used,
                    "days_since_service": (day - ls).days if ls else 999,
                    "days_since_failure": (day - lf).days if lf else 999,
                    "month": day.month,
                    "kind_id": kinds.index(kind) if kind in kinds else -1,
                }
            )
        if not rows:
            return []
        x = pd.DataFrame(rows)
        p = bank.predict("machine_failure", x)
        return [
            self._row(
                "machine_failure",
                f"asset:{r.asset}",
                day + timedelta(days=30),
                v,
                wear_pct=round(r.wear, 1),
            )
            for r, v in zip(x.itertuples(), p, strict=True)
        ]

    # -- drying -----------------------------------------------------------------------------------

    def _drying(self, c, bank, day) -> list[dict]:
        if "drying_days" not in bank:
            return []
        lots = c.execute(
            "SELECT code, processing_method::text, cherry_kg, harvested_on FROM harvest_batches"
            " WHERE status::text = 'drying' AND harvested_on > %s",
            (day - timedelta(days=30),),  # (older 'drying' batches are stale in the books)
        ).fetchall()
        out = []
        for code, method, kg, picked in lots:
            washed = method == "washed"
            # (the books don't say when drying began: the day after picking for naturals,
            # after pulping and two days' fermentation for washed coffee)
            d0 = picked + timedelta(days=2 if washed else 1)
            m = mast_days(c, d0 - timedelta(days=3), d0)
            fc = regional(c, d0)
            x = pd.DataFrame(
                [
                    {
                        "washed": float(washed),
                        "kg": float(kg or 0),
                        "month": d0.month,
                        "obs_rain_3d": m.obs_rain_3d.iloc[-1],
                        "obs_solar": m.obs_solar.iloc[-1],
                        "fc_rain_7d": fc.rain_mm.sum() if len(fc) else np.nan,
                        "fc_pop_7d": fc.rain_chance.mean() if len(fc) else np.nan,
                    }
                ]
            )
            days = float(bank.predict("drying_days", x)[0])
            ready = d0 + timedelta(days=round(days))
            out.append(
                self._row(
                    "drying_days",
                    f"batch:{code}",
                    ready,
                    days,
                    bank.rmse("drying_days"),
                    started=d0.isoformat(),
                    days_left=max(0, (ready - day).days),
                )
            )
        return out

    # -- milk -------------------------------------------------------------------------------------

    def _milk(self, c, bank, day) -> list[dict]:
        if "milk_week" not in bank:
            return []
        m = pd.DataFrame(
            c.execute(
                "SELECT ca.code, m.milked_on, sum(m.litres)::float FROM milkings m JOIN cattle ca"
                " ON ca.id = m.cattle_id WHERE m.milked_on > %s AND m.milked_on <= %s"
                " GROUP BY 1, 2",
                (day - timedelta(days=14), day),
            ).fetchall(),
            columns=["cow", "day", "l"],
        )
        herd = {
            e.split(":", 1)[1]: d or {}
            for e, d in c.execute(
                "SELECT DISTINCT ON (entity) entity, detail FROM entity_state"
                " WHERE entity LIKE 'animal:%%'"
                " AND time < %s ORDER BY entity, time DESC",
                (_t(day + timedelta(days=1)),),
            )
        }
        treated = {
            r[0]
            for r in c.execute(
                "SELECT DISTINCT ca.code FROM cattle_health_events h"
                " JOIN cattle ca ON ca.id = h.cattle_id"
                " WHERE h.treatment IS NOT NULL AND h.occurred_on > %s AND h.occurred_on <= %s",
                (day - timedelta(days=7), day),
            )
        }
        rows = []
        for cow, g in m.groupby("cow"):
            s = g.set_index("day").l.reindex(pd.date_range(day - timedelta(days=13), day).date)
            if s.tail(7).isna().sum() > 2 or pd.isna(s.iloc[-1]):
                continue
            h = herd.get(cow, {})
            rows.append(
                {
                    "cow": cow,
                    "l_last": s.iloc[-1],
                    "l_3d": s.tail(3).mean(),
                    "l_7d": s.tail(7).mean(),
                    "l_14d": s.mean(),
                    "dim": h.get("days_in_milk"),
                    "pregnant": float(bool(h.get("pregnant"))),
                    "in_treatment": float(cow in treated),
                    "month": day.month,
                }
            )
        if not rows:
            return []
        x = pd.DataFrame(rows)
        p = bank.predict("milk_week", x)
        sd = bank.rmse("milk_week")
        return [
            self._row(
                "milk_week",
                f"animal:{r.cow}",
                day + timedelta(days=7),
                max(0.0, v),
                sd,
                last_week=round(r.l_7d, 2),
            )
            for r, v in zip(x.itertuples(), p, strict=True)
        ]

    # -- hives ------------------------------------------------------------------------------------

    def _hives(self, c, bank, day, mast) -> list[dict]:
        if "hive_stores" not in bank:
            return []
        ins = pd.DataFrame(
            c.execute(
                "SELECT h.code, i.inspected_on, i.frames, i.stores_kg"
                " FROM hive_inspections i JOIN hives h"
                " ON h.id = i.hive_id WHERE i.inspected_on > %s AND i.inspected_on <= %s"
                " ORDER BY 2",
                (day - timedelta(days=21), day),
            ).fetchall(),
            columns=["hive", "day", "frames", "stores"],
        )
        rows = []
        for hive, g in ins.groupby("hive"):
            last = g.iloc[-1]
            d = last.day
            prev = g.stores.iloc[-2] if len(g) > 1 else np.nan
            fc = regional(c, d)
            r14 = mast.obs_rain.loc[d - timedelta(days=13) : d].sum() if d in mast.index else np.nan
            x = {
                "hive": hive,
                "day": d,
                "stores": float(last.stores),
                "frames": float(last.frames),
                "d_stores": float(last.stores) - prev,
                "month": d.month,
                "rain_14d": r14,
                "fc_rain_7d": fc.rain_mm.sum() if len(fc) else np.nan,
            }
            x["doy_sin"], x["doy_cos"] = _doy(d)
            rows.append(x)
        if not rows:
            return []
        x = pd.DataFrame(rows)
        p = bank.predict("hive_stores", x)
        sd = bank.rmse("hive_stores")
        return [
            self._row(
                "hive_stores",
                f"hive:{r.hive}",
                r.day + timedelta(days=14),
                max(0.0, v),
                sd,
                inspected=round(r.stores, 2),
                inspected_on=r.day.isoformat(),
            )
            for r, v in zip(x.itertuples(), p, strict=True)
        ]

    # -- alerts -----------------------------------------------------------------------------------

    def _alerts(self, rows: list[dict], day: date, now: datetime) -> None:
        a = self.alerts
        raised: dict[str, set] = {"block": set(), "machine": set(), "harvest": set()}
        for r in rows:
            m, e, v = r["model"], r["entity"], r["value"]
            if m in ("rust_risk", "borer_risk") and v >= RISK_ALERT:
                unit = e.split(":", 1)[1]
                block = unit.split("-")[0]
                pest = "leaf rust" if m == "rust_risk" else "the berry borer"
                spray = "bordeaux" if m == "rust_risk" else "beauveria"
                key = (e, m)
                raised["block"].add(key)
                a.raise_(
                    key,
                    "block",
                    "act" if v >= 0.7 else "watch",
                    f"{unit}: {pest} likely to cross the spray threshold",
                    f"{v:.0%} chance within 4 weeks (forecast model; "
                    f"{r['detail'].get('warm_wet_hours_7d', 0):.0f} warm leaf-wet hours this week)",
                    now,
                    order={"action": "spray", "block": block, "product": spray},
                    forecast=True,
                    risk=round(v, 3),
                )
        # soil drying ahead: the forecast reaches the stress line this week; it isn't there yet
        soil = [r for r in rows if r["model"] == "soil_moisture"]
        for block in {r["entity"] for r in soil}:
            mine = sorted(
                (r for r in soil if r["entity"] == block), key=lambda r: r["detail"]["lead"]
            )
            dry = next((r for r in mine if r["detail"]["available"] < DRY_AVAILABLE), None)
            if dry is not None and mine[0]["detail"]["available"] >= DRY_AVAILABLE:
                key = (block, "drying ahead")
                raised["block"].add(key)
                code = block.split(":")[1]
                a.raise_(
                    key,
                    "block",
                    "watch",
                    f"{code}: soil drying, stress in ~{dry['detail']['lead']} days",
                    f"forecast available water {dry['detail']['available']:.0%} by "
                    f"{dry['target_day']:%d %b} at the forecast rain (stress below "
                    f"{DRY_AVAILABLE:.0%})",
                    now,
                    order={"action": "irrigate", "block": code, "mm": 25},
                    forecast=True,
                )
        # picking crew short next week
        week1 = [r for r in rows if r["model"] == "picking_load" and r["detail"]["week"] == 1]
        if week1:
            need = sum(r["value"] for r in week1)
            rate = np.mean(
                [PICK_RATE_KG_PER_DAY["AR" if r["entity"].endswith("AR") else "RB"] for r in week1]
            )
            can = SEASONAL_PICKERS * ATTENDANCE * rate * PICKING_DAYS
            if need > can:
                top = sorted(week1, key=lambda r: -r["value"])[:3]
                key = ("estate", "picking crew short")
                raised["harvest"].add(key)
                a.raise_(
                    key,
                    "harvest",
                    "act",
                    "Picking crew short next week",
                    f"~{need / 1000:.1f} t of cherry ripens in the next 7 days; {SEASONAL_PICKERS} "
                    f"pickers can take ~{can / 1000:.1f} t. Most in "
                    + ", ".join(
                        f"{r['entity'].split(':')[1]} ({r['value'] / 1000:.1f} t)" for r in top
                    )
                    + ": hire, or send pickers there first",
                    now,
                    order={
                        "action": "pick",
                        "block": top[0]["entity"].split(":")[1].split("-")[0],
                        "pickers": 10,
                    },
                    forecast=True,
                )
        for r in rows:
            if r["model"] == "machine_failure" and r["value"] >= MACHINE_ALERT:
                code = r["entity"].split(":", 1)[1]
                key = (r["entity"], "failure risk")
                raised["machine"].add(key)
                a.raise_(
                    key,
                    "machine",
                    "act" if r["value"] >= 0.5 else "watch",
                    f"{code}: breakdown risk",
                    f"{r['value']:.0%} chance of a breakdown within 30 days "
                    f"(forecast model; wear {r['detail'].get('wear_pct', 0):.0f}%)",
                    now,
                    order={"action": "service", "asset": code},
                    forecast=True,
                )
        for cat, keys in raised.items():
            for k in [k for k, x in a.alerts.items() if x.category == cat and k not in keys]:
                a.resolve(k, now, "the forecast no longer shows it")

    # -- the hourly second opinion ----------------------------------------------------------------

    def second_opinion(self, c: psycopg.Connection, rows, m5_open: set, now: datetime) -> int:
        """rows: (sensor, measurement, measured_at, value) that arrived this hour."""
        bank = self.bank()
        if bank is None or "fault_stuck" not in bank:
            return 0
        x = self.opinion.features(rows)
        if x.empty:
            return 0
        notes = []
        for kind in ("stuck", "spike"):
            name = f"fault_{kind}"
            if name not in bank:
                continue
            p = bank.predict(name, x)
            for r, v in zip(x.itertuples(), p, strict=True):
                if v >= FAULT_NOTE and r.sensor not in m5_open:
                    notes.append((r.sensor, kind, r.measured_at, float(v), r.value))
        if not notes:
            return 0
        day = now.date()
        seen = set()
        with c.cursor() as cur:
            for sensor, kind, at, p, value in notes:
                if (sensor, kind) in seen:
                    continue
                seen.add((sensor, kind))
                cur.execute(
                    "INSERT INTO twin_forecasts (made_on, model, entity, target_day, value, detail)"
                    " VALUES (%s, 'fault_second_opinion', %s, %s, %s, %s)",
                    (
                        day,
                        f"sensor:{sensor}",
                        day,
                        p,
                        json.dumps({"kind": kind, "at": at.isoformat(), "value": value}),
                    ),
                )
        return len(seen)


def _f(v):
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else float(v)
