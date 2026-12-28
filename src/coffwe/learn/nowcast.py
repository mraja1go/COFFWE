# ruff: noqa: E501
"""Phase 6 M2: the berry-borer nowcast -- today's true share of berries bored, per coffee unit.

Phase 5's Pest brain acted on the raw signals: the last week's scouting (where at least 10
bushes were graded) and the weekly trap catch. In a thinly scouted block the true borer could sit
above both action levels for weeks. The nowcast combines everything the estate knows about a
unit -- scouting of every age, the traps, sprays and gleaning, the crop on the bushes, the
weather -- into one estimate with a range, trained on the factory's seasons against the answer
key.

Judged on the validation seeds against what it would replace:
  error       mean absolute error, overall and for thinly vs well scouted units
  range       the 10-90% range holds the truth about 80% of the time
  decision    on weekly checks (Saturdays): weeks past 5% bored caught, and false alarms among
              weeks under 3% -- the nowcast at the action level (3.5%) against the Phase 5
              rule (scouting 3.5% with 10+ bushes, or traps 30+, or 25+ where unscouted)

    uv run python -m coffwe.learn nowcast
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "learn" / "borer.parquet"
MODELS = ROOT / "data" / "learn" / "models"
FEATURES = [
    "doy",
    "variety_ar",
    "scout_n_7d",
    "scout_mean_7d",
    "rover_share_7d",
    "scout_n_14d",
    "scout_mean_14d",
    "scout_n_28d",
    "scout_mean_28d",
    "days_since_scouted",
    "last_scout_mean",
    "trap_last",
    "trap_prev",
    "days_since_trap",
    "days_since_beauveria",
    "days_since_gleaning",
    "hanging_kg",
    "green_kg",
    "rain_7d",
    "rain_28d",
    "tmean_14d",
]
HIGH, LOW, ACT = 0.05, 0.03, 0.035  # the spray threshold, a clearly-low level, the action level


def _x(df: pd.DataFrame) -> pd.DataFrame:
    from coffwe.learn.features import cap

    df = cap(df).assign(
        variety_ar=(df.variety == "AR").astype(int)
    )  # (the same caps as when deciding)
    return df[FEATURES].astype(float)


def phase5_rule(df: pd.DataFrame) -> pd.Series:
    """The Phase 5 Pest brain's borer trigger, on the same information."""
    scouted = df.scout_n_7d >= 10
    return (
        (scouted & (df.scout_mean_7d >= ACT))
        | (df.trap_last >= 30)
        | (~scouted & (df.trap_last >= 25))
    )


def simple_estimate(df: pd.DataFrame, typical: float) -> pd.Series:
    """The simple thing to beat: the last week's scouting where there's enough of it, else the
    last scouting of any age, else the season's typical level."""
    est = df.scout_mean_7d.where(df.scout_n_7d >= 10)
    est = est.fillna(df.last_scout_mean)
    return est.fillna(typical)  # (the training seasons' typical level: never the validation's)


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    df = pd.read_parquet(DATA)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    models = {
        "mean": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0
        ),
        "q10": HistGradientBoostingRegressor(
            loss="quantile", quantile=0.1, max_iter=300, learning_rate=0.05, random_state=0
        ),
        "q90": HistGradientBoostingRegressor(
            loss="quantile", quantile=0.9, max_iter=300, learning_rate=0.05, random_state=0
        ),
    }
    for m in models.values():
        m.fit(_x(tr), tr.truth)
    p = {k: m.predict(_x(va)) for k, m in models.items()}
    simple = simple_estimate(va, float(tr.truth.median())).to_numpy()
    y = va.truth.to_numpy()
    thin = (va.scout_n_7d < 10).to_numpy()

    def mae(a, mask=None):
        mask = np.ones(len(y), bool) if mask is None else mask
        return round(
            float(np.mean(np.abs(a[mask] - y[mask]))) * 100, 3
        )  # (points of berries bored)

    sat = (va.day.dt.dayofweek == 5).to_numpy()  # weekly checks
    high, low = sat & (y >= HIGH), sat & (y < LOW)
    rule = phase5_rule(va).to_numpy()
    now_fires = p["mean"] >= ACT

    def decision(fires):
        return {
            "high_weeks_caught": round(float(fires[high].mean()), 3) if high.any() else None,
            "false_alarms_in_low_weeks": round(float(fires[low].mean()), 3),
            "fires": round(float(fires[sat].mean()), 3),
        }

    report = {
        "rows": {
            "train": len(tr),
            "validation": len(va),
            "validation_weeks_past_5pct": int(high.sum()),
        },
        "mae_points": {
            "nowcast": {
                "all": mae(p["mean"]),
                "thin_scouting": mae(p["mean"], thin),
                "well_scouted": mae(p["mean"], ~thin),
            },
            "simple (last scouting)": {
                "all": mae(simple),
                "thin_scouting": mae(simple, thin),
                "well_scouted": mae(simple, ~thin),
            },
        },
        "range_10_90_holds_truth": round(float(np.mean((y >= p["q10"]) & (y <= p["q90"]))), 3),
        "decision": {"nowcast at 3.5%": decision(now_fires), "Phase 5 rule": decision(rule)},
    }
    from sklearn.inspection import permutation_importance

    sample = va.sample(min(20000, len(va)), random_state=0)
    imp = permutation_importance(
        models["mean"],
        _x(sample),
        sample.truth,
        n_repeats=3,
        random_state=0,
        scoring="neg_mean_absolute_error",
    )
    order = np.argsort(-imp.importances_mean)
    report["inputs_it_relies_on"] = {
        FEATURES[i]: round(float(imp.importances_mean[i]) * 100, 3) for i in order[:10]
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": FEATURES, "models": models}, MODELS / "borer_nowcast.joblib")
    (MODELS / "borer_nowcast.json").write_text(json.dumps(report, indent=1))
    return report
