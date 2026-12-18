"""Phase 4 M6b: the records the forecasts need (district forecast, traps, sprays), the
answer key, the twin's nightly forecaster and its alerts, the scoreboard, and the learned
detector's second opinion."""

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import psycopg
import pytest

from coffwe.feed.ingest import psycopg_url
from coffwe.sim.estate import IST_ZONE
from coffwe.sim.truth import TruthStore
from coffwe.twin.forecasts import ForecastAlerts, Forecaster, SecondOpinion


@pytest.fixture(scope="module")
def db(db_run):
    from tests.conftest import _test_db_url

    return psycopg_url(_test_db_url())


# --- the records ------------------------------------------------------------------------------


def test_the_batch_run_writes_the_forecast_traps_sprays_and_answer_key(db):
    with psycopg.connect(db) as c:
        n = {
            t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("regional_forecasts", "trap_counts", "ipm_log", "answer_key_daily")
        }
        leads = c.execute("SELECT DISTINCT lead_days FROM regional_forecasts").fetchall()
    assert all(v > 0 for v in n.values()), n
    assert sorted(x[0] for x in leads) == list(range(1, 8))


def test_the_answer_key_is_the_simulators_truth(db, db_run):
    s = TruthStore(db_run.run_dir)
    cd = s.read("coffee_daily").reset_index()
    cd = cd[(cd.date >= "2027-01-01") & (cd.date < "2027-02-01")]
    w = s.read("weather_hourly")
    rain = w.rainfall[(w.index >= "2027-01-10") & (w.index < "2027-01-11")].sum()
    with psycopg.connect(db) as c:
        ripened = c.execute(
            "SELECT sum(value) FROM answer_key_daily WHERE attr = 'ripened_kg'"
            " AND day >= '2027-01-01' AND day < '2027-02-01'"
        ).fetchone()[0]
        r = c.execute(
            "SELECT value FROM answer_key_daily WHERE entity = 'estate' AND attr = 'rain_mm'"
            " AND day = '2027-01-10'"
        ).fetchone()[0]
    assert ripened == pytest.approx(cd.ripened_kg.sum(), rel=1e-3)
    assert r == pytest.approx(rain, abs=1e-3)


# --- the forecaster ----------------------------------------------------------------------------

MODELS = Path("data/ml/models")
needs_models = pytest.mark.skipif(
    not (MODELS / "machine_failure.joblib").exists(), reason="no trained models (coffwe.ml train)"
)


@needs_models
def test_the_nightly_forecaster_runs_on_the_estates_books(db):
    from coffwe.twin.runner import TwinRunner, TwinState
    from coffwe.twin.soilwater import SoilWaterFilter

    day = date(2027, 1, 18)  # mid-harvest: picking, yield, machines, cows, hives
    r = TwinRunner.__new__(TwinRunner)
    r.db_url = db
    r.s = TwinState(0, "x", datetime.now(IST_ZONE), SoilWaterFilter())
    with psycopg.connect(db) as c:
        r._crop_days(c, day)
        f = Forecaster()
        end = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=IST_ZONE)
        f.daily(c, day, r.s.soil, r.s.crop, end)
        got = dict(
            c.execute(
                "SELECT model, count(*) FROM twin_forecasts WHERE made_on = %s GROUP BY 1", (day,)
            ).fetchall()
        )
        pick = c.execute(
            "SELECT entity, value, lo, hi, detail FROM twin_forecasts WHERE made_on = %s"
            " AND model = 'picking_load'",
            (day,),
        ).fetchall()
        c.rollback()
    assert all(s.startswith("ok") for s in f.status.values()), f.status
    for m in ("picking_load", "machine_failure", "milk_week", "hive_stores", "yield_oct"):
        assert got.get(m), (m, got)
    assert got["picking_load"] == 15 * 4  # every coffee unit, four weeks ahead
    for _e, v, lo, hi, detail in pick:
        assert v >= 0 and lo < v < hi and 1 <= detail["week"] <= 4


def test_forecast_alerts_for_pests_crews_and_machines_and_they_clear():
    f = Forecaster()
    now = datetime(2027, 1, 18, tzinfo=IST_ZONE)
    d = date(2027, 1, 18)
    rows = [
        {
            "model": "rust_risk",
            "entity": "crop:B8-AR",
            "value": 0.8,
            "target_day": d,
            "detail": {"warm_wet_hours_7d": 61},
        },
        {
            "model": "machine_failure",
            "entity": "asset:PULPER-01",
            "value": 0.3,
            "target_day": d,
            "detail": {"wear_pct": 77},
        },
    ] + [
        {
            "model": "picking_load",
            "entity": f"crop:B{i}-RB",
            "value": 4000.0,
            "target_day": d,
            "detail": {"week": 1},
        }
        for i in range(1, 6)
    ]
    f._alerts(rows, d, now)
    titles = {a.title for a in f.alerts.alerts.values()}
    assert "B8-AR: leaf rust likely to cross the spray threshold" in titles
    assert "PULPER-01: breakdown risk" in titles
    assert "Picking crew short next week" in titles
    spray = f.alerts.alerts[("crop:B8-AR", "rust_risk")].detail["order"]
    assert spray == {"action": "spray", "block": "B8", "product": "bordeaux"}
    f._alerts([], d + timedelta(days=1), now + timedelta(days=1))  # the risk has passed
    assert not f.alerts.alerts and len(f.alerts.closed) == 3
    assert isinstance(f.alerts, ForecastAlerts)


def test_soil_drying_ahead_is_raised_before_the_bushes_are_stressed():
    f = Forecaster()
    d = date(2027, 3, 1)
    soil = [
        {
            "model": "soil_moisture",
            "entity": "block:B3",
            "value": 0.2,
            "target_day": d + timedelta(days=k),
            "detail": {"lead": k, "available": 0.4 - 0.05 * k, "now": 0.25},
        }
        for k in range(1, 8)
    ]
    f._alerts(soil, d, datetime(2027, 3, 1, tzinfo=IST_ZONE))
    a = f.alerts.alerts[("block:B3", "drying ahead")]
    assert a.title == "B3: soil drying, stress in ~6 days"
    assert a.detail["order"]["action"] == "irrigate"


# --- the scoreboard ----------------------------------------------------------------------------


def test_the_scoreboard_grades_against_the_answer_key_and_the_records(db):
    from coffwe.twin.views import forecast_score

    day = date(2027, 2, 10)
    with psycopg.connect(db) as c:
        truth = c.execute(
            "SELECT value FROM answer_key_daily WHERE entity = 'estate' AND attr = 'tmax_c'"
            " AND day = %s",
            (day,),
        ).fetchone()[0]
        rec = c.execute("SELECT tmax_c FROM weather_register WHERE day = %s", (day,)).fetchone()[0]
        c.execute("DELETE FROM twin_forecasts")
        c.execute(
            "INSERT INTO twin_forecasts (made_on, model, entity, target_day, value, detail)"
            " VALUES (%s, 'weather_tmax', 'estate', %s, %s, %s)",
            (
                day - timedelta(days=1),
                day,
                truth + 1.0,
                '{"district": {"tmax_c": %s}}' % (truth + 3),
            ),
        )
        c.commit()
    try:
        s = forecast_score(db, datetime(2027, 2, 20, tzinfo=IST_ZONE))
    finally:
        with psycopg.connect(db) as c:
            c.execute("DELETE FROM twin_forecasts")
            c.commit()
    (m,) = s["models"]
    assert m["vs_truth"] == pytest.approx(1.0, abs=1e-4)
    assert m["vs_records"] == pytest.approx(abs(truth + 1 - rec), abs=1e-4)
    assert m["district_vs_truth"] == pytest.approx(3.0, abs=1e-4)


# --- the learned detector's second opinion ------------------------------------------------------


def test_second_opinion_features_look_one_reading_behind():
    op = SecondOpinion()
    t0 = datetime(2027, 1, 1, tzinfo=IST_ZONE)
    rows = [
        ("FS-B1-air_temperature", "air_temperature", t0 + timedelta(minutes=15 * k), v)
        for k, v in enumerate([20.0, 20.4, 20.4, 20.4, 20.4, 31.0, 20.5])
    ]
    x = op.features(rows)
    assert len(x) == len(rows) - 2  # (the first has no predecessor, the last no successor)
    spike = x[x.value == 31.0].iloc[0]
    assert spike.d_prev == pytest.approx(10.6) and spike.d_next == pytest.approx(-10.5)
    assert x[x.value == 20.4].run.max() == 4
    assert np.isfinite(x.roll_sd).all()


def test_the_twin_score_grades_estimates_against_the_truth():
    """M9 found Twin -> Score empty since M6b: a second `SCORED` (forecast models) in views.py
    replaced the (kind, attribute) map, so no estimate was ever graded."""
    from coffwe.twin.views import SCORED, score

    assert ("block", "soil_moisture") in SCORED
    est = {
        "block:B1": {"soil_moisture": {"value": 0.30, "sd": 0.01}},
        "animal:C01": {"milk_l_day": {"value": 9.0, "sd": 0.2}},
    }
    truth = {"block:B1": {"soil_moisture": 0.31}, "animal:C01": {"milk_l_day": 10.0}}
    s = score(est, truth)
    assert len(s["rows"]) == 2
    assert s["summary"]["Soil water (m³/m³)"]["coverage_2sd"] == 1.0  # (0.01 off, inside ±0.02)
    assert s["summary"]["Milk (L/day)"]["coverage_2sd"] == 0.0  # (1 L off, outside ±0.4)
