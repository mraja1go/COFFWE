"""Every dead plant is uprooted and replaced, under the same tag (after M8): uprooted within
~2 weeks, replanted with the rains -- or within a month where dry-season irrigation runs --
with seedlings from the stores; the place's history is kept."""

from datetime import date, datetime

import numpy as np
import pytest

from coffwe.sim.estate import IST_ZONE, SPINUP_START, Estate
from coffwe.sim.plants import STATUS_CODE


def _estate_at(day: date, irrigate: bool = False) -> Estate:
    e = Estate(42, SPINUP_START, True)
    if irrigate:
        t0 = datetime.combine(SPINUP_START, datetime.min.time(), tzinfo=IST_ZONE)
        e.controls.add("policy", {"dry_irrigation": True}, t0, None, t0, "test")
    while e.day < day:
        e.step_day()
    return e


def _events(e, tag):
    return [(x["event"], x["day"]) for x in e.plants.events if x["tag"] == tag]


@pytest.fixture(scope="module")
def december():
    return _estate_at(date(2026, 12, 1))


def test_a_dead_plant_is_uprooted_then_waits_as_a_gap(december):
    e = december
    p = e.plants
    j = int(np.flatnonzero(p.is_coffee & p.alive)[0])
    p._die(j, e.day, "test")
    for _ in range(16):
        e.step_day()
    ev = _events(e, str(p.tag[j]))
    assert [x for x, _ in ev][-2:] == ["died", "uprooted"]
    assert 3 <= (ev[-1][1] - ev[-2][1]).days <= 15
    assert p.status()[j] == STATUS_CODE["gap"] and not p.alive[j]


def test_gaps_are_replanted_with_the_rains_from_the_stores():
    e = _estate_at(date(2027, 6, 1))
    p = e.plants
    js = [int(j) for j in np.flatnonzero(p.is_coffee & p.alive)[:5]]
    for j in js:
        p._die(j, e.day, "test")
    stock = e.harvest.ledger.on_hand["SAP-RB"] + e.harvest.ledger.on_hand["SAP-AR"]
    while e.day < date(2027, 8, 1):
        e.step_day()
    for j in js:
        ev = [x for x, _ in _events(e, str(p.tag[j]))]
        assert ev[-3:] == ["died", "uprooted", "replanted"]
        assert p.alive[j] and p.generation[j] >= 1 and p.age[j] < 1
    used = [
        m
        for m in e.harvest.ledger.movements
        if m.item_code in ("SAP-AR", "SAP-RB") and m.reason == "used" and m.day >= date(2027, 6, 1)
    ]
    assert len(used) >= len(js) and stock >= 0


def test_with_dry_season_irrigation_gaps_are_replanted_within_a_month():
    e = _estate_at(date(2027, 1, 5), irrigate=True)
    p = e.plants
    j = int(np.flatnonzero(p.is_coffee & p.alive)[10])
    p._die(j, e.day, "test")
    for _ in range(60):
        e.step_day()
    ev = _events(e, str(p.tag[j]))
    assert [x for x, _ in ev][-3:] == ["died", "uprooted", "replanted"]
    assert (ev[-1][1] - ev[-3][1]).days <= 60
    replant = next(
        x for x in e.plants.events if x["tag"] == str(p.tag[j]) and x["event"] == "replanted"
    )
    assert "hand-watered" in replant["cause"] and "planting no." in replant["cause"]


def test_a_replant_order_digs_out_the_dead_first(december):
    e = december
    p = e.plants
    j = int(np.flatnonzero(p.is_coffee & p.alive)[50])
    p._die(j, e.day, "test")
    p.replant(j, e.day, "your order")
    assert [x for x, _ in _events(e, str(p.tag[j]))][-3:] == ["died", "uprooted", "replanted"]
    assert p.alive[j] and j not in p.uprooted


def test_estate_now_at_the_end_of_a_day():
    """M9: between the day's last hour and its close, hour is 24 -- that's 00:00 tomorrow."""
    from datetime import date, datetime
    from types import SimpleNamespace

    from coffwe.sim.estate import IST_ZONE, Estate

    e = SimpleNamespace(day=date(2027, 1, 31), hour=24)
    assert Estate.now.fget(e) == datetime(2027, 2, 1, 0, 0, tzinfo=IST_ZONE)
