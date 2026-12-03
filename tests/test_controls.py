"""Phase 4 M3c: the control book -- your weather and the pests you introduce."""

from datetime import date, datetime, timedelta

import numpy as np
import pytest

from coffwe.sim.controls import SCENARIOS, ControlBook, WeatherMod
from coffwe.sim.estate import IST_ZONE, Estate

T0 = datetime(2026, 3, 1, tzinfo=IST_ZONE)


def test_weather_mods_change_the_hour_coherently():
    wx = {"air_temperature": 20.0, "rainfall": 0.0, "relative_humidity": 60.0,
          "solar_radiation": 500.0, "wind_speed": 2.0, "barometric_pressure": 870.0}  # fmt: skip
    hot = WeatherMod(temp_c=5, humidity_pct=-15).apply(wx, 12)
    assert hot["air_temperature"] == 25.0 and hot["relative_humidity"] == 45.0
    rain = SCENARIOS["harvest_rain"][1].apply(wx, 14)
    assert rain["rainfall"] == pytest.approx(20 / 6)
    assert rain["solar_radiation"] < 500 and rain["relative_humidity"] >= 92  # rain brings cloud
    assert SCENARIOS["harvest_rain"][1].apply(wx, 9)["rainfall"] == 0  # afternoons only
    assert SCENARIOS["storm"][1].apply(wx, 3)["wind_speed"] == 8.0


def test_new_sliders_replace_the_old_and_nothing_changes_the_past():
    book = ControlBook()
    a = book.add("weather_sliders", {"temp_c": 2}, T0, None, T0)
    b = book.add("weather_sliders", {"temp_c": 4}, T0 + timedelta(hours=5), None, T0)
    assert (
        a.status == "done" and a.end == b.start and len(book.active(T0 + timedelta(hours=6))) == 1
    )
    late = book.add("scenario", {"name": "drought"}, T0 - timedelta(days=3), None, T0)
    assert late.start == T0  # can't start in the past
    with pytest.raises(ValueError):
        book.add("teleport", {}, T0, None, T0)
    book.cancel(b.id, T0 + timedelta(hours=8))
    assert not book.active(T0 + timedelta(hours=9), {"weather_sliders"})


def test_a_heat_wave_runs_its_course_then_nature_resumes():
    base, hot = Estate(seed=3, start=T0.date()), Estate(seed=3, start=T0.date())
    hot.controls.add("scenario", {"name": "heat_wave"}, T0, T0 + timedelta(days=3), T0)
    for _ in range(5):
        base.step_day()
        hot.step_day()
    t_base = np.array([w["air_temperature"] for w in base.weather_hours])
    t_hot = np.array([w["air_temperature"] for w in hot.weather_hours])
    assert np.allclose(t_hot[: 3 * 24] - t_base[: 3 * 24], 5.0)
    assert np.allclose(t_hot[3 * 24 :], t_base[3 * 24 :])  # over: back to nature's weather
    # soil dries faster in the heat (more evaporation)
    assert (
        hot.block_hours[3 * 24 - 1]["soil_moisture"].mean()
        <= base.block_hours[3 * 24 - 1]["soil_moisture"].mean()
    )


def test_an_introduced_rust_outbreak_keeps_block_and_plants_in_agreement():
    e = Estate(seed=4, start=date(2026, 9, 1))
    e.step_day()
    c = e.controls.add(
        "outbreak", {"pest": "rust", "block": "B8", "severity": 0.6}, e.now, None, e.now
    )
    e.step_hour()
    assert c.status == "done" and c.result["plants"] > 10
    unit, pl = e.pests.unit("B8-AR"), e.plants
    idx = pl.units["B8-AR"]
    assert pl.rust[idx][pl.alive[idx]].mean() == pytest.approx(unit.rust_incidence, abs=1e-6)
    near = pl.near(idx, c.result["x"], c.result["y"], 6.0) > 0
    assert pl.rust[idx][near].mean() > 3 * pl.rust[idx][~near].mean()  # it starts at the spot


def test_stem_borer_spreads_in_flight_season_and_kills():
    e = Estate(seed=4, start=date(2026, 9, 25))
    e.step_day()
    # natural spread: nobody uproots (the default policy would fight it once tracing starts)
    e.controls.add("policy", {"stem_borer_uprooting": False}, e.now, None, e.now)
    e.controls.add("outbreak", {"pest": "stem_borer", "block": "B9"}, e.now, None, e.now)
    for _ in range(300):
        e.step_day()
    causes = [ev["cause"] for ev in e.plants.events]
    assert (e.plants.wsb > 0).sum() > 10 and "white stem borer" in causes


def test_mould_on_the_yard_costs_outturn():
    e = Estate(seed=2, start=date(2026, 1, 1))  # a crop needs the year's flowering
    drying = []
    for _ in range(400):  # step into the harvest until a batch is on the yard
        e.step_day()
        drying = [b for b in e.harvest.batches if b.status == "drying"]
        if drying:
            break
    assert drying
    e.controls.add("outbreak", {"pest": "drying_mould", "severity": 0.3}, e.now, None, e.now)
    for _ in range(15):
        e.step_day()
    for b in drying:
        assert getattr(b, "quality_loss", 0) == 0.3
        if b.output_kg:
            from coffwe.sim.harvest import OUTTURN

            assert b.output_kg == pytest.approx(b.cherry_kg * OUTTURN[b.method] * 0.7, abs=0.01)
