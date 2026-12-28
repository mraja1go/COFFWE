"""Phase 6 M3: the learned brains' inputs at decision time are exactly what their models were
trained on (the datasets' rows for the same unit and day)."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DB = "coffwe_h_s2030_baseline"  # (a validation season from the factory)
DAYS = [date(2026, 12, 5), date(2027, 1, 20), date(2027, 3, 14), date(2027, 8, 30)]


def _conn():
    import psycopg
    from dotenv import load_dotenv

    from coffwe.feed.ingest import psycopg_url
    from coffwe.validate.run import db_url

    load_dotenv(ROOT / ".env")
    try:
        return psycopg.connect(psycopg_url(db_url(DB)), connect_timeout=3)
    except Exception:
        pytest.skip(f"no factory database {DB}")


def _compare(today: pd.DataFrame, rows: pd.DataFrame, cols: list[str], key: str = "unit"):
    m = today.merge(rows, on=key, suffixes=("_now", "_set"))
    assert len(m) == len(today) > 0
    for c in cols:
        a, b = m[f"{c}_now"].astype(float).to_numpy(), m[f"{c}_set"].astype(float).to_numpy()
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-9, atol=1e-9)
        assert same.all(), (c, m.loc[~same, key].tolist(), a[~same], b[~same])


def test_borer_inputs_tonight_are_the_training_rows():
    from coffwe.learn.features import borer_today, cap
    from coffwe.learn.nowcast import FEATURES

    path = ROOT / "data" / "learn" / "borer.parquet"
    if not path.exists():
        pytest.skip("no borer dataset")
    data = cap(pd.read_parquet(path, filters=[("seed", "==", 2030), ("arm", "==", "baseline")]))
    cols = [c for c in FEATURES if c != "variety_ar"]
    with _conn() as c:
        for d in DAYS:
            _compare(borer_today(c, d), data[data.day == pd.Timestamp(d)], cols)


def test_rust_inputs_tonight_are_the_training_rows():
    from coffwe.learn.features import cap, rust_today
    from coffwe.learn.risk import RUST_FEATURES

    path = ROOT / "data" / "learn" / "rust.parquet"
    if not path.exists():
        pytest.skip("no rust dataset")
    data = cap(pd.read_parquet(path, filters=[("seed", "==", 2030), ("arm", "==", "baseline")]))
    with _conn() as c:
        for d in DAYS:
            _compare(rust_today(c, d), data[data.day == pd.Timestamp(d)], RUST_FEATURES)


def test_hive_inputs_tonight_are_the_training_rows():
    from coffwe.learn.features import cap, hive_today
    from coffwe.learn.hives import FEATURES

    path = ROOT / "data" / "learn" / "hive.parquet"
    if not path.exists():
        pytest.skip("no hive dataset")
    data = cap(pd.read_parquet(path, filters=[("seed", "==", 2030), ("arm", "==", "baseline")]))
    with _conn() as c:
        for d in DAYS:
            rows = data[data.day == pd.Timestamp(d)]
            if len(rows):
                _compare(
                    hive_today(c, d).merge(rows[["hive"]], on="hive"), rows, FEATURES, key="hive"
                )


def test_machine_inputs_tonight_are_the_training_rows():
    from coffwe.learn.features import cap, machine_today

    path = ROOT / "data" / "learn" / "machine.parquet"
    if not path.exists():
        pytest.skip("no machine dataset")
    data = cap(pd.read_parquet(path, filters=[("seed", "==", 2030), ("arm", "==", "baseline")]))
    cols = [
        "usage",
        "usage_30d",
        "days_since_service",
        "days_since_failure",
        "failures_365d",
        "month",
    ]
    with _conn() as c:
        for d in DAYS:
            _compare(machine_today(c, d), data[data.day == pd.Timestamp(d)], cols, key="asset")
