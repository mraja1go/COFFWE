"""The M6 model ladders: for every prediction, baselines first, then linear, forest and
boosting -- trained on the training seeds, scored on the six seeds no model has seen.

A baseline is what you'd do without machine learning: assume nothing changes
(persistence), assume an ordinary year (climatology), trust the regional forecast as
issued, use the estate's own crop count, or M5's hand-written rule. A model only earns
its place by beating them, on seasons it never trained on.

    uv run python -m coffwe.ml train [task ...]   -> data/ml/models/, data/ml/metrics.json
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coffwe.ml.factory import load

OUT = Path("data/ml")
FOREST_ROWS = 300_000  # (each tree sees at most this many rows: forests are slow on millions)


def _known(d: pd.DataFrame) -> pd.DataFrame:
    """How the estate is run is something it knows: features from the run's variant."""
    v = d["variant"]
    return d.assign(
        fert_scale=np.select([v == "lean-fertilizer", v == "rich-fertilizer"], [0.5, 1.4], 1.0),
        ipm=(v != "no-ipm").astype(float),
        irrigates=(v != "no-irrigation").astype(float),
    )


def _ladder(kind: str, n: int) -> dict:
    share = min(1.0, FOREST_ROWS / max(n, 1))
    imp = SimpleImputer(strategy="median")
    if kind == "reg":
        return {
            "linear": make_pipeline(imp, StandardScaler(), Ridge(alpha=1.0)),
            "forest": make_pipeline(
                SimpleImputer(strategy="median"),
                RandomForestRegressor(
                    200, min_samples_leaf=5, max_samples=share, n_jobs=-1, random_state=0
                ),
            ),
            "boosting": HistGradientBoostingRegressor(
                max_iter=400, learning_rate=0.05, random_state=0
            ),
        }
    return {
        "linear": make_pipeline(imp, StandardScaler(), LogisticRegression(max_iter=3000)),
        "forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                200, min_samples_leaf=5, max_samples=share, n_jobs=-1, random_state=0
            ),
        ),
        "boosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.05, random_state=0
        ),
    }


def _rmse(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def _reg_scores(y, p) -> dict:
    return {"rmse": _rmse(y, p), "mae": float(mean_absolute_error(y, p))}


def _clf_scores(y, p) -> dict:
    y, p = np.asarray(y), np.clip(np.asarray(p, float), 0, 1)
    out = {"brier": float(brier_score_loss(y, p)), "base_rate": float(y.mean())}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.mean() < 1 and np.ptp(p) > 0 else None
    hit = p >= 0.5
    out["precision"] = float(y[hit].mean()) if hit.any() else None
    out["recall"] = float(hit[y == 1].mean()) if (y == 1).any() else None
    return out


def _importance(model, x, y, kind, features, n=20_000) -> list:
    if len(x) > n:
        idx = np.random.default_rng(0).choice(len(x), n, replace=False)
        x, y = x.iloc[idx], np.asarray(y)[idx]
    scoring = "neg_root_mean_squared_error" if kind == "reg" else "neg_brier_score"
    r = permutation_importance(model, x, y, scoring=scoring, n_repeats=3, random_state=0)
    order = np.argsort(-r.importances_mean)[:8]
    return [(features[i], float(r.importances_mean[i])) for i in order]


def climb(name, kind, train, test, features, target, baselines, offset=None, weight=None) -> dict:
    """Fit the ladder for one target; score baselines and models on the test seeds.

    `offset`: a column the models predict the change from (persistence + a learned change).
    `baselines`: {name: predictions on the test seeds}."""
    xtr, xte = train[features], test[features]
    ytr, yte = train[target].to_numpy(float), test[target].to_numpy(float)
    if offset is not None:
        ytr = ytr - train[offset].to_numpy(float)
    score = _reg_scores if kind == "reg" else _clf_scores
    rows = [{"model": b, "kind": "baseline", **score(yte, p)} for b, p in baselines.items()]
    best, fitted = None, {}
    for m, model in _ladder(kind, len(train)).items():
        sw = None if weight is None else train[weight].to_numpy(float)
        step = model.steps[-1][0] if hasattr(model, "steps") else None
        model.fit(xtr, ytr, **({f"{step}__sample_weight": sw} if step else {"sample_weight": sw}))
        p = model.predict(xte) if kind == "reg" else model.predict_proba(xte)[:, 1]
        if offset is not None:
            p = p + test[offset].to_numpy(float)
        rows.append({"model": m, "kind": "model", **score(yte, p)})
        fitted[m] = (model, p)
    key = "rmse" if kind == "reg" else "brier"
    best = min((r for r in rows if r["kind"] == "model"), key=lambda r: r[key])["model"]
    base = min((r for r in rows if r["kind"] == "baseline"), key=lambda r: r[key])
    for r in rows:
        r["skill"] = 1 - r[key] / base[key] if base[key] else None
    model, pred = fitted[best]
    yimp = yte - (test[offset].to_numpy(float) if offset is not None else 0)
    imp = _importance(model, xte, yimp, kind, features)
    (OUT / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": features, "target": target, "kind": kind, "offset": offset},
        OUT / "models" / f"{name}.joblib",
    )
    return {
        "name": name,
        "kind": kind,
        "target": target,
        "rows": rows,
        "best": best,
        "best_baseline": base["model"],
        "importance": imp,
        "n_train": len(train),
        "n_test": len(test),
        "_pred": pred,
    }


# --- the tasks ------------------------------------------------------------------------------

SOIL_X = [
    "twin_sm",
    "twin_sm_sd",
    "twin_avail",
    "probe_sm",
    "probe_bias",
    "obs_rain",
    "obs_rain_3d",
    "obs_rain_7d",
    "obs_tmax",
    "obs_rh",
    "obs_solar",
    "fs_rh",
    "fc_rain",
    "fc_pop",
    "lead",
    "fc",
    "wp",
    "shade",
    "steep",
    "doy_sin",
    "doy_cos",
    "irrigates",
]


def _soil_long(d: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for k in range(1, 8):
        p = d.copy()
        p["lead"] = k
        p["fc_rain"] = d[f"fc_rain_{k}"]
        p["fc_pop"] = d[[f"fc_pop_{j}" for j in range(1, k + 1)]].mean(axis=1)
        p["y"] = d[f"y_sm_{k}"]
        parts.append(p)
    return pd.concat(parts, ignore_index=True)


def soil() -> list[dict]:
    tr, te = (_soil_long(_known(load("soil", w))) for w in ("train", "test"))
    r = climb(
        "soil_moisture",
        "reg",
        tr,
        te,
        SOIL_X,
        "y",
        {
            "persistence (twin's estimate now)": te.twin_sm,
            "persistence (raw probe now)": te.probe_sm,
        },
        offset="twin_sm",
    )
    pred = r.pop("_pred")
    r["by_lead"] = [
        {
            "lead": k,
            "persistence": _rmse(te.y[te.lead == k], te.twin_sm[te.lead == k]),
            "model": _rmse(te.y[te.lead == k], pred[te.lead.to_numpy() == k]),
        }
        for k in range(1, 8)
    ]
    return [r]


WX_X = [
    "lead_days",
    "tmax_c",
    "tmin_c",
    "rain_mm",
    "rain_chance",
    "rh_pct",
    "wind_ms",
    "obs_tmax",
    "obs_tmin",
    "obs_rh",
    "obs_rain",
    "obs_rain_3d",
    "obs_pressure",
    "obs_dpressure",
    "doy_sin",
    "doy_cos",
]


def weather() -> list[dict]:
    tr, te = load("weather", "train"), load("weather", "test")
    for d in (tr, te):
        d["wet"] = (d.t_rain >= 1).astype(float)
    clim = tr.groupby("month")[["t_tmax", "t_tmin", "wet", "t_rain"]].mean()
    c = clim.reindex(te.month)
    out = []
    for name, target, raw, persist in (
        ("weather_tmax", "t_tmax", "tmax_c", "obs_tmax"),
        ("weather_tmin", "t_tmin", "tmin_c", "obs_tmin"),
    ):
        r = climb(
            name,
            "reg",
            tr,
            te,
            WX_X,
            target,
            {
                "climatology": c[target].to_numpy(),
                "persistence (today's mast)": te[persist],
                "regional forecast as issued": te[raw],
            },
        )
        out.append(r)
    r = climb(
        "weather_wet_day",
        "clf",
        tr,
        te,
        WX_X,
        "wet",
        {
            "climatology": c["wet"].to_numpy(),
            "persistence (wet today?)": (te.obs_rain >= 1).astype(float),
            "regional forecast as issued": te.rain_chance,
        },
    )
    out.append(r)
    r = climb(
        "weather_rain_mm",
        "reg",
        tr,
        te,
        WX_X,
        "t_rain",
        {"climatology": c["t_rain"].to_numpy(), "regional forecast as issued": te.rain_mm},
    )
    out.append(r)
    for r in out:  # skill by lead: the forecast as issued vs the corrected one
        pred = r.pop("_pred")
        raw = {
            "weather_tmax": te.tmax_c,
            "weather_tmin": te.tmin_c,
            "weather_wet_day": te.rain_chance,
            "weather_rain_mm": te.rain_mm,
        }[r["name"]]
        y = te[r["target"]].to_numpy(float)
        f = _rmse if r["kind"] == "reg" else (lambda a, b: float(np.mean((a - b) ** 2)))
        r["by_lead"] = [
            {"lead": k, "raw": f(y[m], raw.to_numpy()[m]), "model": f(y[m], pred[m])}
            for k in range(1, 8)
            if (m := te.lead_days.to_numpy() == k).any()
        ]
    return out


PEST_X = [
    "warmwet_7d",
    "warmwet_14d",
    "leafwet_14d",
    "fs_temp_14d",
    "rain_14d",
    "scout_rust_share",
    "scout_rust_mean",
    "scout_bored",
    "traps_14d",
    "days_since_bordeaux",
    "days_since_beauveria",
    "arabica",
    "shade",
    "doy_sin",
    "doy_cos",
    "ipm",
]
RUST_RULE_HOURS = 40  # M5's rust-weather alert: 40+ warm leaf-wet hours in a week


def pest() -> list[dict]:
    tr0, te0 = (_known(load("pest", w)) for w in ("train", "test"))
    out = []
    # (rust: Arabica only -- Robusta is largely resistant and never crosses the threshold)
    tr, te = (d.dropna(subset=["y_rust"]).query("arabica == 1") for d in (tr0, te0))
    rate = tr.y_rust.mean()
    r = climb(
        "rust_risk",
        "clf",
        tr,
        te,
        PEST_X,
        "y_rust",
        {
            "base rate": np.full(len(te), rate),
            "M5 rule (rust weather alert)": (
                (te.warmwet_7d >= RUST_RULE_HOURS) & (te.arabica == 1)
            ).astype(float),
            "scouting now (share of leaves with rust)": te.scout_rust_share.fillna(0).clip(0, 1),
        },
    )
    r.pop("_pred")
    out.append(r)
    tr, te = tr0.dropna(subset=["y_borer"]), te0.dropna(subset=["y_borer"])
    rate = tr.y_borer.mean()
    r = climb(
        "borer_risk",
        "clf",
        tr,
        te,
        PEST_X,
        "y_borer",
        {
            "base rate": np.full(len(te), rate),
            "scouting now (share of berries bored)": (te.scout_bored.fillna(0) * 10).clip(0, 1),
        },
    )
    r.pop("_pred")
    out.append(r)
    return out


YIELD_X = {
    "jun": [
        "arabica",
        "shade",
        "elev",
        "blossom_events",
        "blossom_pct",
        "first_blossom_doy",
        "rain_jan_may",
        "dry_days_mar_may",
        "soil_n",
        "soil_k",
        "soil_ph",
        "fert_scale",
        "ipm",
        "irrigates",
    ],
}
YIELD_X["oct"] = YIELD_X["jun"] + ["count_kg_per_bush", "rain_to_date"]


def yields() -> list[dict]:
    out = []
    for asof in ("jun", "oct"):
        tr, te = (_known(load("yield", w)) for w in ("train", "test"))
        tr, te = tr[tr["asof"] == asof], te[te["asof"] == asof]
        clim = tr.groupby("variety").y_kg_per_plant.mean()
        base = {"climatology (an ordinary season)": te.variety.map(clim).to_numpy()}
        if asof == "oct":
            base["the estate's crop count"] = te.count_kg_per_bush.to_numpy()
        r = climb(f"yield_{asof}", "reg", tr, te, YIELD_X[asof], "y_kg_per_plant", base)
        pred = r.pop("_pred")
        # the number that matters: the estate's season total, per test season
        t = te.assign(pred=pred * te.plants, got=te.y_kg)
        for b, p in base.items():
            t[b] = np.nan_to_num(p) * te.plants
        g = t.groupby(["seed", "season"])[["got", "pred", *base]].sum()
        r["estate_total_error_pct"] = {
            "model": float((abs(g.pred - g.got) / g.got).mean() * 100),
            **{b: float((abs(g[b] - g.got) / g.got).mean() * 100) for b in base},
        }
        out.append(r)
    return out


# --- the fault detector, against M5's rules --------------------------------------------------

FAULT_X = ["meas", "value", "d_prev", "d_next", "run", "roll_sd", "d_peers", "at_limit"]
FAULTS = ("stuck", "spike")


def _episodes(d: pd.DataFrame, flag: np.ndarray, label: str) -> pd.DataFrame:
    """Runs of consecutive readings with `flag` set, per sensor: (sensor, start, end)."""
    x = d.assign(f=flag)[["sensor", "measured_at", "f"]].sort_values(["sensor", "measured_at"])
    new = x.f & ~(x.f.shift(fill_value=False) & (x.sensor == x.sensor.shift()))
    x["ep"] = new.cumsum()
    e = (
        x[x.f]
        .groupby("ep")
        .agg(sensor=("sensor", "first"), start=("measured_at", "min"), end=("measured_at", "max"))
    )
    return e.assign(kind=label).reset_index(drop=True)


def _grade(truth: pd.DataFrame, alarms: pd.DataFrame, slack=timedelta(hours=2)) -> dict:
    """Episodes caught (an alarm on that sensor within [start, end + slack]) with the delay;
    alarms with no episode behind them."""
    caught, delays = 0, []
    for e in truth.itertuples():
        a = alarms[
            (alarms.sensor == e.sensor)
            & (alarms.start >= e.start - slack)
            & (alarms.start <= e.end + slack)
        ]
        if len(a):
            caught += 1
            delays.append(max(0.0, (a.start.min() - e.start).total_seconds() / 3600))
    false = 0
    for a in alarms.itertuples():
        t = truth[
            (truth.sensor == a.sensor)
            & (truth.start <= a.start + slack)
            & (truth.end >= a.start - slack)
        ]
        false += not len(t)
    return {
        "episodes": len(truth),
        "caught": caught,
        "median_delay_h": float(np.median(delays)) if delays else None,
        "alarms": len(alarms),
        "false_alarms": false,
    }


def _m5_alarms(te: pd.DataFrame) -> pd.DataFrame:
    """Replay the test readings through M5's Diagnoser, hour by hour, and collect its
    stuck and spike alerts as alarms (sensor, start = the reading it points at)."""
    from coffwe.twin.diagnosis import Diagnoser, Reading

    out = []
    for seed, g in te.groupby("seed"):
        dg = Diagnoser()
        g = g.sort_values("measured_at")
        hours = g.measured_at.dt.floor("1h")
        for h, hg in g.groupby(hours):
            rs = [
                Reading(
                    s,
                    s.rsplit("-", 1)[0],
                    m,
                    t.to_pydatetime(),
                    t.to_pydatetime(),
                    float(v),
                )
                for s, m, t, v in zip(
                    hg.sensor, hg.measurement, hg.measured_at, hg.value, strict=True
                )
            ]
            dg.observe((h + timedelta(hours=1)).to_pydatetime(), rs)
            for a in dg.pending_writes():
                entity, kind = a.key
                if kind in FAULTS:  # (re-sent each hour while open: duplicates dropped)
                    at = a.detail.get("at")
                    start = pd.Timestamp(at) if at else pd.Timestamp(a.raised_at)
                    out.append((seed, entity.split(":", 1)[1], kind, start))
    a = pd.DataFrame(out, columns=["seed", "sensor", "kind", "start"]).drop_duplicates()
    return a


def fault() -> list[dict]:
    tr, te = load("fault", "train"), load("fault", "test")
    results = []
    preds = {}
    for kind in FAULTS:
        tr[f"is_{kind}"] = (tr.label == kind).astype(float)
        te[f"is_{kind}"] = (te.label == kind).astype(float)
        r = climb(
            f"fault_{kind}",
            "clf",
            tr,
            te,
            FAULT_X,
            f"is_{kind}",
            {"never (base rate)": np.full(len(te), float((tr.label == kind).mean()))},
            weight="w",
        )
        preds[kind] = r.pop("_pred")
        results.append(r)
    # episodes: the learned detector vs M5's rules, on the same answer key
    m5 = _m5_alarms(te)
    for r, kind in zip(results, FAULTS, strict=True):
        grades = {"M5 rules": [], "learned": []}
        for seed, g in te.groupby("seed"):
            idx = g.index.to_numpy()
            truth = _episodes(g, (g.label == kind).to_numpy(), kind)
            learned = _episodes(g, preds[kind][idx] >= 0.5, kind)
            rule = m5[(m5.seed == seed) & (m5.kind == kind)]
            grades["learned"].append(_grade(truth, learned))
            grades["M5 rules"].append(_grade(truth, rule))
        r["episodes"] = {}
        for who, gs in grades.items():
            d = pd.DataFrame(gs)
            r["episodes"][who] = {
                "episodes": int(d.episodes.sum()),
                "caught": int(d.caught.sum()),
                "median_delay_h": float(d.median_delay_h.median())
                if d.median_delay_h.notna().any()
                else None,
                "alarms": int(d.alarms.sum()),
                "false_alarms": int(d.false_alarms.sum()),
            }
    return results


TASKS = {"weather": weather, "soil": soil, "pest": pest, "yield": yields, "fault": fault}


def train(tasks=None) -> dict:
    path = OUT / "metrics.json"
    metrics = json.loads(path.read_text()) if path.exists() else {}
    for t in tasks or TASKS:
        t0 = datetime.now()
        print(f"training {t} ...", flush=True)
        for r in TASKS[t]():
            metrics[r["name"]] = r | {"task": t, "trained_at": t0.isoformat(timespec="seconds")}
            best = next(x for x in r["rows"] if x["model"] == r["best"])
            k = "rmse" if r["kind"] == "reg" else "brier"
            print(
                f"  {r['name']}: best {r['best']} {k}={best[k]:.4f} "
                f"(skill {best['skill']:+.0%} over {r['best_baseline']})",
                flush=True,
            )
        print(f"  ({(datetime.now() - t0).seconds}s)")
        path.parent.mkdir(parents=True, exist_ok=True)  # (saved after every task)
        path.write_text(json.dumps(metrics, indent=1, default=str))
    return metrics
