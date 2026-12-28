"""Phase 6: the trained models, loaded once, and their predictions for the learned brains."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = Path(__file__).resolve().parents[3] / "data" / "learn" / "models"


@cache
def load(name: str) -> dict:
    import joblib

    return joblib.load(MODELS / f"{name}.joblib")


def borer_nowcast(x: pd.DataFrame) -> pd.DataFrame:
    """Today's share of berries bored per unit: mean and its 10-90% range."""
    from coffwe.learn.nowcast import _x

    m = load("borer_nowcast")["models"]
    X = _x(x)
    return pd.DataFrame(
        {k: np.clip(m[k].predict(X), 0, 1) for k in ("mean", "q10", "q90")}, index=x.index
    )


def borer_risk(x: pd.DataFrame) -> np.ndarray:
    """Chance of crossing 5% bored within 28 days (for units below it now)."""
    from coffwe.learn.nowcast import _x

    return load("pest_risk")["borer"]["model"].predict_proba(_x(x))[:, 1]


def rust_risk(x: pd.DataFrame) -> np.ndarray:
    """Chance an Arabica unit's leaf rust crosses 8% within 28 days."""
    from coffwe.learn.risk import RUST_FEATURES

    return load("pest_risk")["rust"]["model"].predict_proba(x[RUST_FEATURES].astype(float))[:, 1]


def hive_stores(x: pd.DataFrame) -> np.ndarray:
    """Each hive's honey stores (kg) in 14 days."""
    m = load("hive_stores")
    return np.clip(m["model"].predict(x[m["features"]].astype(float)), 0, None)


def machine_breakdown(x: pd.DataFrame) -> np.ndarray:
    """Chance each working machine breaks down within 30 days."""
    from coffwe.learn.machines import weibull_30d

    m = load("machine_breakdown")
    kinds, params = m["kinds"], m["weibull"]
    x = x.assign(
        kind_id=x.kind.map({k: i for i, k in enumerate(kinds)}).fillna(-1),
        weibull_30d=[
            weibull_30d(u, du, *params[k]) if k in params else 0.0
            for u, du, k in zip(x.usage, x.usage_30d, x.kind, strict=True)
        ],
    )
    return m["model"].predict_proba(x[m["features"]].astype(float))[:, 1]


def pickable_tomorrow(x: pd.DataFrame) -> np.ndarray:
    """Cherry each unit's crew will find tomorrow (kg)."""
    m = load("pickable_tomorrow")
    return np.clip(m["model"].predict(x[m["features"]].astype(float)), 0, None)


def available_water_3d(x: pd.DataFrame) -> np.ndarray:
    """Each block's available water (share of the plant-available range) in 3 days."""
    m = load("available_water_3d")
    return m["model"].predict(x[m["features"]].astype(float))
