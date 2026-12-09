"""Phase 4 M6a: the regional forecast feed, the data factory's datasets, and the model
ladders and fault grading -- on small runs and synthetic data (the real training runs
take minutes and live under data/ml)."""

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from coffwe.estate_data import in_late_tail, in_picking_season
from coffwe.sim.estate import WeatherFeed
from coffwe.sim.forecast import RegionalForecast

# --- the regional forecast -----------------------------------------------------------------


@pytest.fixture(scope="module")
def forecasts():
    start = date(2026, 1, 1)
    wx = WeatherFeed(7, start, date(2027, 1, 10))
    f = RegionalForecast(7)
    for k in range(365):
        f.issue(start + timedelta(days=k), wx)
    fc = pd.DataFrame(f.issued)
    w = wx.frame
    truth = pd.DataFrame(
        {
            "rain": w.rainfall.groupby(w.index.date).sum(),
            "tmax": w.air_temperature.groupby(w.index.date).max(),
        }
    )
    return fc.join(truth, on="target_day")


def test_the_forecast_is_warm_and_dry_like_lower_ground(forecasts):
    assert 1.5 < (forecasts.tmax_c - forecasts.tmax).mean() < 2.5
    wet = forecasts[forecasts.rain >= 1]
    assert wet.rain_mm.sum() < 0.9 * wet.rain.sum()


def test_its_errors_grow_with_lead_time(forecasts):
    err = forecasts.assign(e=(forecasts.tmax_c - forecasts.tmax) ** 2).groupby("lead_days").e.mean()
    assert err[1] < err[3] < err[5] < err[7]  # (a year's sample: the trend, not each step)
    wet = forecasts.rain >= 1
    brier = ((forecasts.rain_chance - wet) ** 2).groupby(forecasts.lead_days).mean()
    assert brier[1] < brier[7]


def test_the_forecast_is_deterministic_and_issued_for_seven_days(forecasts):
    start, wx = date(2026, 3, 1), WeatherFeed(7, date(2026, 1, 1), date(2027, 1, 10))
    a, b = RegionalForecast(7).issue(start, wx), RegionalForecast(7).issue(start, wx)
    assert a == b and [x["lead_days"] for x in a] == list(range(1, 8))


# --- the picking season recurs ----------------------------------------------------------------


def test_seasonal_pickers_come_back_every_year():
    assert not in_picking_season(date(2026, 1, 15))  # (spin-up: before the first contract)
    for y in (2026, 2027, 2028):
        assert in_picking_season(date(y, 12, 1)) and in_picking_season(date(y + 1, 2, 10))
        assert not in_picking_season(date(y + 1, 6, 1))
        assert in_late_tail(date(y + 1, 3, 15)) and not in_picking_season(date(y + 1, 3, 15))


# --- the datasets ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def built():
    """The datasets from the golden seed-42 run (16 months), if it's been simulated."""
    run = Path("data/sim/20260101-20270501-seed42")
    if not (run / "regional_forecast").exists():
        pytest.skip("run `python -m coffwe.sim run` first")
    from coffwe.ml import datasets as D
    from coffwe.sim.truth import TruthStore

    s = TruthStore(run)
    obs = D.observe(run, 42)
    mast, fsb = D.daily_obs(obs)
    tw, tb = D.truth_daily(s)
    fc = s.read("regional_forecast").reset_index().drop(columns=["day"])
    for c in ("issued_on", "target_day"):
        fc[c] = pd.to_datetime(fc[c]).dt.date
    return {"obs": obs, "mast": mast, "fsb": fsb, "tw": tw, "tb": tb, "fc": fc, "store": s}


def test_soil_targets_are_the_truth_days_ahead(built):
    from coffwe.ml import datasets as D

    twin = D.twin_soil(built["obs"][built["obs"].measured_at < "2026-04-01"])
    d = D.soil_dataset(42, built["mast"], built["fsb"], twin, built["tb"], built["fc"])
    tb = built["tb"].set_index(["day", "block"]).t_sm
    row = d.iloc[len(d) // 2]
    assert row.y_sm_3 == pytest.approx(tb[(row.day + timedelta(days=3), row.block)])
    assert row.fc_rain_7 >= row.fc_rain_1  # (forecast rain is cumulative over the lead)
    # the twin's estimate is close to the truth tonight; the raw probe carries its bias
    assert abs(d.twin_sm - d.t_sm_0).mean() < abs(d.probe_sm - d.t_sm_0).mean()


def test_weather_rows_pair_each_forecast_with_the_day_it_was_for(built):
    from coffwe.ml import datasets as D

    d = D.weather_dataset(42, built["mast"], built["tw"], built["fc"])
    assert set(d.lead_days) == set(range(1, 8))
    assert (
        (pd.to_datetime(d.target_day) - pd.to_datetime(d.issued_on)).dt.days == d.lead_days
    ).all()


def test_fault_rows_keep_every_fault_and_weight_the_healthy_sample(built):
    from coffwe.ml import datasets as D

    full = D.fault_dataset(42, built["obs"])
    some = D.fault_dataset(42, built["obs"], ok_rate=0.1)
    assert (some.label != "ok").sum() == (full.label != "ok").sum()
    assert some.w.sum() == pytest.approx(len(full), rel=0.02)
    stuck = full[full.label == "stuck"]
    assert stuck.run.median() > full[full.label == "ok"].run.median()


# --- the ladder and the grading --------------------------------------------------------------


def test_the_ladder_beats_a_baseline_on_a_learnable_problem(tmp_path, monkeypatch):
    from coffwe.ml import models

    monkeypatch.setattr(models, "OUT", tmp_path)
    rng = np.random.default_rng(0)
    n = 3000
    d = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "seed": rng.integers(0, 10, n)}
    )
    d["y"] = 2 * np.sin(2 * d.a) + 0.3 * d.b**2 + rng.normal(0, 0.1, n)
    tr, te = d[d.seed < 8], d[d.seed >= 8]
    r = models.climb("toy", "reg", tr, te, ["a", "b"], "y", {"mean": np.full(len(te), tr.y.mean())})
    rows = {x["model"]: x for x in r["rows"]}
    assert rows["boosting"]["rmse"] < 0.5 * rows["mean"]["rmse"]
    assert rows["boosting"]["rmse"] < rows["linear"]["rmse"]  # (it isn't a straight line)
    assert r["importance"][0][0] == "a" and (tmp_path / "models" / "toy.joblib").exists()


def test_episodes_and_grading():
    from coffwe.ml.models import _episodes, _grade

    t = pd.date_range("2027-01-01", periods=20, freq="15min")
    d = pd.DataFrame({"sensor": "S", "measured_at": t})
    truth = np.zeros(20, bool)
    truth[5:9] = True  # one stuck spell
    flagged = np.zeros(20, bool)
    flagged[[7, 8, 15]] = True  # caught late, plus one false alarm
    g = _grade(
        _episodes(d, truth, "stuck"), _episodes(d, flagged, "stuck"), slack=timedelta(minutes=30)
    )
    assert g["episodes"] == 1 and g["caught"] == 1 and g["false_alarms"] == 1
    assert g["median_delay_h"] == pytest.approx(0.5)
