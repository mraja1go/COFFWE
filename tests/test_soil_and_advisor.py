"""Phase 4 M3c: soil fertility, the fertilizer calendar, soil tests, and the advisor."""

import copy
from datetime import date

import numpy as np
import pytest

from coffwe.sim.estate import Estate
from coffwe.sim.nutrients import DEFAULT_CALENDAR, SUFFICIENT, NutrientModel, due_entries
from coffwe.twin.advisor import _rec
from coffwe.twin.knowledge import KB


@pytest.fixture(scope="module")
def season():
    e = Estate(seed=21, start=date(2026, 1, 1))
    for _ in range(300):
        e.step_day()
    return e


def test_the_default_calendar_keeps_every_block_well_fed(season):
    nm = season.nutrients
    assert (nm.sufficiency() == 1.0).all()
    for nut, level in SUFFICIENT.items():
        assert (nm.pools[nut] > level).all(), nut
    products = {r["product"] for r in nm.log}
    assert {"ROCK-PHOS", "MOP", "NEEM-CAKE", "DOLOMITE"} <= products


def test_an_unfed_soil_runs_down_and_costs_the_crop(season):
    hungry = copy.deepcopy(season)
    hungry.controls.add("fertilizer_plan", {"entries": []}, hungry.now, None, hungry.now)
    hungry.nutrients.pools["K"][:] = 60.0  # potash already short
    hungry.nutrients.pools["N"][:] = 50.0
    for _ in range(30):
        hungry.step_day()
    s = hungry.nutrients.sufficiency()
    assert (s < 1).all()
    assert all(v < 1 for v in hungry.coffee.nutrition.values())  # new flowers set less fruit
    assert all(v > 1 for v in hungry.pests.k_factor.values())  # and leaves rust more easily


def test_fertilizer_releases_slowly_and_dolomite_raises_ph():
    nm = NutrientModel()
    ph0, k0 = nm.pools["pH"][0], nm.pools["K"][0]
    nm.apply(date(2026, 4, 1), 0, "DOLOMITE", 1000, "test")
    nm.apply(date(2026, 4, 1), 0, "MOP", 100, "test")
    nm.step(date(2026, 4, 2), np.zeros(10))
    assert nm.pools["K"][0] > k0 and nm.pools["pH"][0] > ph0 - 0.01
    for _ in range(130):
        nm.step(date(2026, 4, 3), np.zeros(10))
    assert nm.pools["pH"][0] - ph0 == pytest.approx(0.25 - 131 * 0.08 / 365, abs=0.02)


def test_calendar_every_n_years():
    dolomite = [e for e in DEFAULT_CALENDAR if e["product"] == "DOLOMITE"][0]
    assert due_entries([dolomite], date(2026, 4, 10), 2026) == [dolomite]
    assert due_entries([dolomite], date(2027, 4, 10), 2026) == []
    assert due_entries([dolomite], date(2028, 4, 10), 2026) == [dolomite]


def test_soil_tests_measure_with_error(season):
    e = copy.deepcopy(season)
    e.controls.add("order", {"action": "soil_test", "block": "all"}, e.now, None, e.now)
    e.step_hour()
    tests = [t for t in e.nutrients.tests if t["by"] == "your order"]
    assert len(tests) == 10
    true_k = e.nutrients.pools["K"]
    measured = np.array([t["k_kg_ha"] for t in tests])
    assert np.all(np.abs(measured / true_k - 1) < 0.5) and not np.allclose(measured, true_k)


def test_every_kb_entry_is_actionable_and_orders_get_their_target():
    for key, entry in KB.items():
        assert entry["actions"], key
        r = _rec(key, "B5", "act", "evidence", {"block": "B5", "hive": "HV-01", "asset": "PUMP-01"})
        for a in r["actions"]:
            if a["order"]:
                o = a["order"]
                assert "action" in o
                if o["action"] in (
                    "spray",
                    "fertilize",
                    "irrigate",
                    "pick",
                    "replant",
                    "soil_test",
                ):
                    assert o["block"] == "B5"
                if o["action"] == "service":
                    assert o["asset"] == "PUMP-01" and "block" not in o


def test_advisor_on_the_recorded_season(db_run):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.advisor import SEVERITY_RANK, recommendations
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    recs = recommendations(url, date(2026, 12, 20))
    assert recs, "mid-harvest, after a monsoon: something always needs doing"
    assert [SEVERITY_RANK[r["severity"]] for r in recs] == sorted(
        SEVERITY_RANK[r["severity"]] for r in recs
    )
    assert all(r["evidence"] and r["actions"] for r in recs)
    # before the records start, the estate knows nothing to act on from scouting
    early = recommendations(url, date(2026, 11, 1))
    assert not any(r["problem"] in ("leaf_rust", "berry_borer") for r in early)
