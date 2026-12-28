# ruff: noqa: E501
"""Phase 6 M2: the hive-stores forecast -- each hive's honey stores in 14 days.

The Herd brain feeds a hive whose stores are low now or forecast low in two weeks. Phase 4's
forecast was weak through the long dearth (May-September, when stores fall to nothing). This
one learns from the factory's seasons: the twin's estimate of stores and colony strength and how
they've moved, the weather, a coffee blossom nearby, honey taken and sugar fed.

Judged on the validation seeds against "no change" (the twin's estimate today) and the Phase 4
forecast (on the days it was made):
  error      mean absolute error (kg), overall, in the dearth (May-September) and in the flow
             (March-April)
  decision   will the hive be under the feeding line (0.6 kg) in 14 days: caught, and false
             alarms

    uv run python -m coffwe.learn hives
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "learn" / "hive.parquet"
MODELS = ROOT / "data" / "learn" / "models"
FEATURES = [
    "stores",
    "stores_sd",
    "frames",
    "stores_change_7d",
    "stores_change_14d",
    "frames_change_7d",
    "frames_change_14d",
    "rain_14d",
    "rain_28d",
    "tmean_14d",
    "bloom_14d",
    "days_since_harvest",
    "fed_kg_14d",
    "doy",
]
FEED_LINE = 0.6


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor

    df = pd.read_parquet(DATA)
    from coffwe.learn.features import cap

    tr, va = cap(df[df.split == "train"]), cap(df[df.split == "validation"])  # (as when deciding)
    model = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=31, random_state=0
    )
    model.fit(tr[FEATURES].astype(float), tr.true_in_14d.astype(float))
    p = np.clip(model.predict(va[FEATURES].astype(float)), 0, None)
    y = va.true_in_14d.to_numpy(float)
    nochange = va.stores.to_numpy(float)
    month = va.day.dt.month.to_numpy()
    dearth, flow = (month >= 5) & (month <= 9), (month >= 3) & (month <= 4)
    has_m6 = va.m6.notna().to_numpy()

    def mae(a, m):
        return round(float(np.mean(np.abs(a[m] - y[m]))), 3) if m.any() else None

    def errors(a, m=None):
        m = np.ones(len(y), bool) if m is None else m
        return {
            "all": mae(a, m),
            "dearth (May-Sep)": mae(a, m & dearth),
            "flow (Mar-Apr)": mae(a, m & flow),
        }

    def decision(a, m=None):
        m = np.ones(len(y), bool) if m is None else m
        low, ok = m & (y < FEED_LINE), m & (y >= FEED_LINE)
        f = a < FEED_LINE
        return {
            "low_caught": round(float(f[low].mean()), 3),
            "false_alarms": round(float(f[ok].mean()), 3),
        }

    m6 = va.m6.to_numpy(float)
    report = {
        "rows": {
            "train": len(tr),
            "validation": len(va),
            "with_phase4_forecast": int(has_m6.sum()),
        },
        "mae_kg": {"new model": errors(p), "no change": errors(nochange)},
        "on_phase4_days": {
            "new model": errors(p, has_m6),
            "no change": errors(nochange, has_m6),
            "Phase 4 forecast": errors(m6, has_m6),
        },
        "under_the_feeding_line_in_14d": {
            "new model": decision(p),
            "no change": decision(nochange),
            "on_phase4_days": {
                "new model": decision(p, has_m6),
                "Phase 4 forecast": decision(m6, has_m6),
            },
        },
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"features": FEATURES, "model": model}, MODELS / "hive_stores.joblib")
    (MODELS / "hive_stores.json").write_text(json.dumps(report, indent=1))
    return report
