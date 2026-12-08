"""Phase 4 M5c: pepper, areca and honey from harvest to dispatch (simulator), and the stores
-- stock, the next requirements, produce by stage -- as the twin sees them."""

from datetime import date

import pandas as pd
import psycopg
import pytest

from coffwe.feed.ingest import psycopg_url
from coffwe.sim.truth import TruthStore


@pytest.fixture(scope="module")
def lots(db_run):
    p = TruthStore(db_run.run_dir).read("produce_lots").reset_index()
    p["season"] = p.day.dt.year.where(p.day.dt.month < 7, p.day.dt.year + 1)
    return p


def test_pepper_and_areca_are_harvested_in_season_at_realistic_yields(lots):
    for product, months in (("pepper", {12, 1, 2, 3}), ("areca", {11, 12, 1, 2, 3})):
        p = lots[lots["product"] == product]
        assert set(p.day.dt.month) <= months
    full = lots[lots.season == 2027]  # (the 2026 season began before the run did)
    pepper = full[full["product"] == "pepper"].fresh_kg.sum() / 3  # dried black pepper
    areca = full[full["product"] == "areca"].fresh_kg.sum() * 0.35
    assert 0.4 * 8690 < pepper < 0.8 * 8690  # ~0.6 kg a vine
    assert 2.0 * 1360 < areca < 4.0 * 1360  # ~3 kg a palm


def test_every_lot_moves_through_its_stages_in_order(lots):
    for x in lots.itertuples():
        if x.stage == "dispatched":
            assert x.dry_kg and x.dispatched_on is not None
            assert pd.Timestamp(x.dispatched_on) >= pd.Timestamp(x.day.date())
        if x.product in ("pepper", "areca") and x.stage in ("stored", "dispatched"):
            assert x.dry_kg < x.fresh_kg  # dried: lighter


def test_every_honey_harvest_becomes_a_lot(lots, db_run):
    honey = TruthStore(db_run.run_dir).read("honey_harvests").reset_index()
    got = lots[lots["product"] == "honey"]
    assert len(got) == len(honey)
    assert got.fresh_kg.sum() == pytest.approx(honey.honey_kg.sum())


@pytest.fixture(scope="module")
def db(db_run):
    from tests.conftest import _test_db_url

    return psycopg_url(_test_db_url())


def test_the_twin_sees_the_next_fertilizer_requirement_ahead_of_time(db):
    from coffwe.twin.inventory import InventoryAlerts

    a = InventoryAlerts()
    with psycopg.connect(db) as c:
        a.daily(c, date(2027, 4, 1))  # the calendar's May potash and rock phosphate
    need = {k[0]: v for k, v in a.alerts.items() if k[1] == "next requirement"}
    assert "item:MOP" in need
    mop = need["item:MOP"]
    assert mop.detail["needed_on"] == "2027-05-20" and mop.detail["short_kg"] > 0
    assert "buy" in mop.evidence and "by 10 May" in mop.evidence


def test_the_twin_counts_bags_for_the_rest_of_the_harvest_and_lists_produce(db, db_run):
    from coffwe.twin.crop import CropFilter
    from coffwe.twin.inventory import InventoryAlerts, produce, stock

    with psycopg.connect(db) as c:
        items = {s["code"]: s for s in stock(c, date(2026, 12, 15))}
        assert items["JUTE-BAG"]["on_hand"] > 0 and items["DIESEL"]["use_per_day"] > 0
        # (the batch run writes each lot's final state; at its end a few are still in store)
        lots = pd.DataFrame(produce(c, date(2027, 4, 30)))
        assert len(lots) and set(lots["stage"]) <= {"harvested", "drying", "stored"}
        assert {"pepper", "honey"} & set(lots["product"])
        big = CropFilter()  # a crop estimate that leaves far more coffee to come than bags
        for u in big.units.values():
            u.pool[:, 0] = 50_000.0
        a = InventoryAlerts()
        a.daily(c, date(2026, 12, 15), big)
    assert ("item:JUTE-BAG", "next requirement") in a.alerts
