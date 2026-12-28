# ruff: noqa: E501
"""Phase 6 M3: each block's available water in 3 days -- for the Water brain's dry-spell rule.

The Phase 5 rule waters a block forecast to pass your stress threshold within 3 days, using the
Phase 4 soil-water forecast. This model learns, from the factory's seasons, how the twin's soil
water, its rain forecast, the recent weather and irrigation carry a block three days on.

Judged on the validation seeds against "no change" and the Phase 4 forecast:
  error      mean absolute error in available water (share of the plant-available range)
  decision   is the block stressed past your threshold (0.6, the stress line) in 3 days: caught,
             and false alarms (among blocks that won't be)

    uv run python -m coffwe.learn water
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from coffwe.learn.features import WATER_FEATURES

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "learn" / "water.parquet"
MODELS = ROOT / "data" / "learn" / "models"


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    from coffwe.brains.water import stress_from_available

    df = pd.read_parquet(DATA)
    tr, va = df[df.split == "train"], df[df.split == "validation"]
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0
    )
    model.fit(tr[WATER_FEATURES].astype(float), tr.avail_in_3d)
    p = model.predict(va[WATER_FEATURES].astype(float))
    y = va.avail_in_3d.to_numpy(float)
    cand = {
        "new model": p,
        "no change": va.avail.to_numpy(float),
        "Phase 4 forecast": va.m6_avail.fillna(va.avail).to_numpy(float),
    }
    stressed = np.array([stress_from_available(a) >= 0.6 for a in y])

    def decision(a):
        f = np.array([stress_from_available(v) >= 0.6 for v in a])
        return {
            "stressed_caught": round(float(f[stressed].mean()), 3),
            "false_alarms": round(float(f[~stressed].mean()), 3),
        }

    report = {
        "rows": {
            "train": len(tr),
            "validation": len(va),
            "stressed_in_3d": round(float(stressed.mean()), 3),
        },
        "mae_available": {k: round(float(np.mean(np.abs(v - y))), 4) for k, v in cand.items()},
        "stress_in_3d": {k: decision(v) for k, v in cand.items()},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": WATER_FEATURES, "model": model}, MODELS / "available_water_3d.joblib")
    (MODELS / "available_water_3d.json").write_text(json.dumps(report, indent=1))
    return report
