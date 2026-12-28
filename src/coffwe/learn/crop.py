# ruff: noqa: E501
"""Phase 6 M3: tomorrow's pickable cherry per coffee unit -- what the next day's crew will find.

The Phase 5 Harvest brain sizes each block's crew from the twin's estimate of what's ripe today;
that estimate tracks the truth only loosely (r ~ 0.6-0.7), and crews pick tomorrow, after more
has ripened. This model learns, from the factory's seasons, how the twin's crop figures, the
day's picking and the warmth translate into tomorrow's real pickable cherry.

Judged on the validation seeds against the twin's ripe estimate:
  error   mean absolute error (kg per unit-day), in the main harvest (December-February) too
  crews   pickers the estimate calls for (kg / 20 kg a picker-day) against what the true
          pickable cherry would call for: mean difference, and how often within one picker

    uv run python -m coffwe.learn crop
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from coffwe.learn.features import CROP_FEATURES

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "learn" / "crop.parquet"
MODELS = ROOT / "data" / "learn" / "models"
RATE = 20.0  # kg a picker-day (the Harvest brain's default)


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    df = pd.read_parquet(DATA)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0
    )
    model.fit(tr[CROP_FEATURES].astype(float), tr.pickable_tomorrow)
    p = np.clip(model.predict(va[CROP_FEATURES].astype(float)), 0, None)
    y = va.pickable_tomorrow.to_numpy(float)
    twin = va.ripe.fillna(0).clip(lower=0).to_numpy(float)
    twin_plus = (va.ripe.fillna(0) + va.overripe.fillna(0)).clip(lower=0).to_numpy(float)
    peak = va.day.dt.month.isin([12, 1, 2]).to_numpy()

    def mae(a, m=None):
        m = np.ones(len(y), bool) if m is None else m
        return round(float(np.mean(np.abs(a[m] - y[m]))), 1)

    def crews(a):
        k_est, k_true = np.ceil(a / RATE), np.ceil(y / RATE)
        return {
            "mean_abs_pickers_off": round(float(np.mean(np.abs(k_est - k_true))), 2),
            "within_one_picker": round(float(np.mean(np.abs(k_est - k_true) <= 1)), 3),
        }

    cand = {"new model": p, "twin ripe": twin, "twin ripe + over-ripe": twin_plus}
    report = {
        "rows": {"train": len(tr), "validation": len(va)},
        "mae_kg": {k: {"all": mae(v), "Dec-Feb": mae(v, peak)} for k, v in cand.items()},
        "correlation": {k: round(float(np.corrcoef(v, y)[0, 1]), 3) for k, v in cand.items()},
        "crews_vs_true_need": {k: crews(v) for k, v in cand.items()},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": CROP_FEATURES, "model": model}, MODELS / "pickable_tomorrow.joblib")
    (MODELS / "pickable_tomorrow.json").write_text(json.dumps(report, indent=1))
    return report
