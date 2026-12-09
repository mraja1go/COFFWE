"""Phase 4 M7: what-if -- copies of the estate run ahead under plans, across paired weathers,
from the truth and from the twin's belief."""

import pickle
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from coffwe.sim.estate import SPINUP_START, Estate
from coffwe.twin.crop import CropFilter
from coffwe.twin.soilwater import SoilWaterFilter
from coffwe.whatif.engine import (
    MemberWeather,
    PlanItem,
    apply_belief,
    run_whatif,
    summarise,
)

FORK = date(2027, 3, 5)  # the dry season: irrigation and stress matter


@pytest.fixture(scope="module")
def checkpoints(tmp_path_factory):
    """A live-like estate at FORK (unpickled exactly as the live checkpoint is) and a twin."""
    e = Estate(42, SPINUP_START, True)
    for _ in range((FORK - SPINUP_START).days):
        e.step_day()
    d = tmp_path_factory.mktemp("whatif")
    (d / "estate.pkl").write_bytes(pickle.dumps(SimpleNamespace(estate=e)))
    tw = SimpleNamespace(soil=SoilWaterFilter(seed=3), crop=CropFilter(), livestock=None)
    (d / "twin.pkl").write_bytes(pickle.dumps(tw))
    return d, e, tw


def test_member_weathers_are_paired_and_differ_between_members():
    a = MemberWeather(1, SPINUP_START, FORK, None)
    b = MemberWeather(1, SPINUP_START, FORK, None)
    c = MemberWeather(2, SPINUP_START, FORK, None)
    day = FORK + timedelta(days=20)

    def rain(w):
        return sum(
            w.hour(day + timedelta(days=k), h)["rainfall"] for k in range(30) for h in range(24)
        )

    def temps(w):
        return [w.hour(day, h)["air_temperature"] for h in range(24)]

    assert temps(a) == temps(b)  # the same weather for every plan
    assert temps(a) != temps(c) or rain(a) != rain(c)


def test_the_first_week_is_nudged_towards_the_twins_forecast():
    d1 = FORK + timedelta(days=1)
    wet = MemberWeather(3, SPINUP_START, FORK, {d1: {"rain_mm": 40.0, "tmax_c": 35.0}})
    plain = MemberWeather(3, SPINUP_START, FORK, None)

    def day_rain(w):
        return sum(w.hour(d1, h)["rainfall"] for h in range(24))

    def tmax(w):
        return max(w.hour(d1, h)["air_temperature"] for h in range(24))

    assert day_rain(wet) > day_rain(plain) + 5
    assert tmax(wet) == pytest.approx(35.0, abs=0.01)  # (lead 1: full trust)


def test_belief_replaces_what_the_twin_estimates_with_its_member(checkpoints):
    _, e, tw = checkpoints
    copy = pickle.loads(pickle.dumps(e))
    changed = apply_belief(copy, tw, 4)
    th = tw.soil.theta()[4]
    i = [b.code for b in copy.soil.blocks].index("B3")
    assert changed["soil"] == 10
    assert copy.soil.soil[i] / copy.soil.depth_mm[i] == pytest.approx(th[2])
    assert not np.allclose(copy.soil.soil, e.soil.soil)  # (the truth is no longer there)


def test_a_dry_season_plan_against_carrying_on(checkpoints):
    d, _, _ = checkpoints
    plans = {
        "dry-season irrigation on": [PlanItem("policy", {"dry_irrigation": True})],
        "drought test": [PlanItem("scenario", {"name": "drought"}, 0, 20)],
    }
    r = run_whatif(plans, 20, members=2, workers=2, live=d / "estate.pkl", twin=d / "twin.pkl")
    carry = r["plans"]["carry on"]["truth"]
    wet = r["plans"]["dry-season irrigation on"]["truth"]
    # (the estate's default leaves dry-season irrigation off: turning it on is the plan)
    assert wet["irrigation_mm"]["median"] > carry["irrigation_mm"]["median"]
    assert wet["vs_carry_on"]["water_pumped_m3"]["median"] > 0
    assert wet["vs_carry_on"]["stress_block_days"]["median"] < 0
    test = r["plans"]["drought test"]["truth"]["vs_carry_on"]
    assert test["stress_block_days"]["median"] >= 0
    assert set(r["plans"]["carry on"]) == {"truth", "belief"}
    assert {"profit_rs", "revenue_rs", "costs_rs"} <= set(carry)


def test_paired_differences_and_how_often_a_plan_is_ahead():
    base = [{"x": 1.0}, {"x": 5.0}, {"x": 9.0}]
    plan = [{"x": 2.0}, {"x": 4.0}, {"x": 11.0}]
    s = summarise({("carry on", "truth"): base, ("p", "truth"): plan})
    v = s["plans"]["p"]["truth"]["vs_carry_on"]["x"]
    assert v["median"] == 1.0 and v["ahead"] == pytest.approx(2 / 3)


def test_plans_are_checked_by_the_live_estates_own_rules(checkpoints):
    from coffwe.whatif.jobs import normalise

    _, e, _ = checkpoints
    live = SimpleNamespace(s=SimpleNamespace(estate=e))
    got = normalise(live, {"lean": [{"kind": "fertilizer_scale", "params": {"factor": 0.5}}]})
    entries = got["lean"][0].params["entries"]
    assert got["lean"][0].kind == "fertilizer_plan"
    assert entries[0]["kg_per_ha"] == pytest.approx(e.calendar()[0]["kg_per_ha"] * 0.5, abs=0.05)
    for bad in (
        {"kind": "sensor_fault", "params": {}},
        {"kind": "policy", "params": {"nonsense": 1}},
        {"kind": "scenario", "params": {"name": "locusts"}},
    ):
        with pytest.raises(ValueError):
            normalise(live, {"bad": [bad]})
    with pytest.raises(ValueError):
        normalise(live, {"carry on": [{"kind": "policy", "params": {"ipm": False}}]})
