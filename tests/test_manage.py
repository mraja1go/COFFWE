"""Phase 4 M3c: the Manage side -- standing policies and your one-off orders."""

from datetime import date, datetime, time, timedelta

import numpy as np
import pytest

from coffwe.estate_data import BLOCKS
from coffwe.sim.estate import IST_ZONE, Estate
from coffwe.sim.policy import DEFAULTS, effective, validate


def at(day: date, hour: int = 0) -> datetime:
    return datetime.combine(day, time(hour), tzinfo=IST_ZONE)


@pytest.fixture(scope="module")
def dry_season():
    """An estate stepped into February (dry, unirrigated blocks under stress)."""
    e = Estate(seed=11, start=date(2026, 1, 1))
    for _ in range(40):
        e.step_day()
    return e


def test_policy_defaults_are_the_old_rules_and_changes_layer_on():
    e = Estate(seed=1, start=date(2026, 3, 1))
    assert effective(e.controls, date(2026, 3, 1)) == DEFAULTS
    e.controls.add("policy", {"max_pickers": 20}, at(date(2026, 3, 5)), None, e.now)
    e.controls.add(
        "policy", {"max_pickers": 30, "gleaning": False}, at(date(2026, 3, 9)), None, e.now
    )
    assert effective(e.controls, date(2026, 3, 6))["max_pickers"] == 20
    later = effective(e.controls, date(2026, 3, 10))
    assert later["max_pickers"] == 30 and later["gleaning"] is False
    assert validate({"dry_irrigation": "yes", "dry_irrigation_mm": "15"}) == {
        "dry_irrigation": True,
        "dry_irrigation_mm": 15.0,
    }
    with pytest.raises(ValueError):
        validate({"free_coffee": True})


def test_dry_season_irrigation_relieves_stress_within_the_reservoir(dry_season):
    import copy

    base, wet = copy.deepcopy(dry_season), copy.deepcopy(dry_season)
    wet.controls.add(
        "policy", {"dry_irrigation": True, "dry_stress_threshold": 0.3}, wet.now, None, wet.now
    )
    for _ in range(20):
        base.step_day()
        wet.step_day()
    irrigated = [r for r in wet.manager.log if r["reason"] == "dry season"]
    assert irrigated
    stress = lambda e: 1 - np.mean([h["water_stress"] for h in e.block_hours[-24 * 10 :]])  # noqa: E731
    assert stress(wet) < stress(base)
    assert wet.water.volume < base.water.volume  # the water came out of the reservoir
    assert wet.water.volume >= -1e-9


def test_picking_days_and_ordered_crews(dry_season):
    import copy

    e = copy.deepcopy(dry_season)  # Feb: the late-season tail is still being picked
    tomorrow = e.day
    e.controls.add("policy", {"picking_days": []}, e.now, None, e.now)  # nobody picks...
    e.controls.add(
        "order", {"action": "pick", "block": "B8", "pickers": 4}, at(tomorrow, 9), None, e.now
    )
    for _ in range(3):
        e.step_day()
    picked_days = {r["date"].date() for r in e.harvest_rows if r["date"].date() >= tomorrow}
    blocks = {r["block_code"] for r in e.harvest_rows if r["date"].date() >= tomorrow}
    assert picked_days <= {tomorrow + timedelta(days=1)}  # ...except your crew, the next dawn
    assert blocks <= {"B8"}


def test_orders_spray_service_hive_and_replant():
    e = Estate(seed=6, start=date(2026, 11, 26))  # the apiary and herd are live from here
    e.step_day()
    for params in (
        {"action": "spray", "block": "B8", "product": "bordeaux"},
        {"action": "service", "asset": "PULPER-01"},
        {"action": "hive", "hive": "HV-01", "do": "feed", "kg": 1.0},
        {"action": "replant", "block": "B5"},
    ):
        e.controls.add("order", params, e.now, None, e.now)
    e.step_hour()
    done = {c.params["action"]: c for c in e.controls.controls}
    assert all(c.status == "done" for c in done.values())
    assert all(p.protection == 1.0 for p in e.pests.block_units("B8"))
    assert e.machines.machines["PULPER-01"].status == "maintenance"
    assert "stores_kg" in done["hive"].result or "note" in done["hive"].result
    if "stores_kg" in done["hive"].result:  # the beekeeper writes the feeding in the log
        assert e.bees.feedings[-1] | {} == {
            "day": e.day,
            "hive_code": "HV-01",
            "sugar_kg": 1.0,
            "reason": "your order",
        }
    assert done["replant"].result["replanted"] >= 0
    with pytest.raises(ValueError):
        e.controls.add("order", {"action": "teleport"}, e.now, None, e.now)


def test_uprooting_stops_stem_borer(dry_season):
    import copy

    runs = {}
    for uproot in (True, False):
        e = copy.deepcopy(dry_season)
        e.controls.add("policy", {"stem_borer_uprooting": uproot}, e.now, None, e.now)
        e.controls.add(
            "outbreak", {"pest": "stem_borer", "block": "B9", "severity": 1.0}, e.now, None, e.now
        )
        for _ in range(345):  # past 25 Nov: scouting (and so uprooting) starts with the records
            e.step_day()
        runs[uproot] = int((e.plants.wsb > 0).sum())
        if uproot:
            assert any(ev["cause"] == "uprooted (stem borer)" for ev in e.plants.events)
    assert runs[True] < runs[False]


def test_blocks_index_matches_water_areas():
    assert len(Estate(seed=1, start=date(2026, 3, 1)).water.area) == len(BLOCKS)
