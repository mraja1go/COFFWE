"""Phase 4 M4b: the estate's crop records, and the twin's ripe-crop estimate from them."""

from datetime import date, timedelta

import numpy as np
import psycopg
import pytest

from coffwe.twin.evaluate import crop


@pytest.fixture(scope="module")
def season(db_run):
    return db_run.run_dir


def test_the_estate_keeps_crop_records(db_run):
    from coffwe.feed.ingest import psycopg_url
    from tests.conftest import _test_db_url

    with psycopg.connect(psycopg_url(_test_db_url())) as c:
        n = {
            t: c.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
            for t in ("blossom_records", "crop_counts", "ripeness_counts", "picking_register")
        }
        assert all(v > 0 for v in n.values()), n
        # the October count covers every block and variety with a crop
        counted = c.execute(
            "SELECT count(*) FROM crop_counts WHERE counted_on = '2026-10-15'"
        ).fetchone()[0]
        assert counted >= 10
        # the register's field kg and the batches' cherry kg agree (less handling loss)
        reg, batches = c.execute(
            "SELECT (SELECT sum(picked_kg) FROM picking_register WHERE picked_on >= '2026-11-25'),"
            " (SELECT sum(cherry_kg) FROM harvest_batches)"
        ).fetchone()
    assert 0.9 * float(reg) <= float(batches) <= float(reg)


def test_each_record_tells_the_twin_more(season):
    physics = crop(season, "2026-01-01", "2027-03-01", "2026-11-01", use=())
    counted = crop(season, "2026-01-01", "2027-03-01", "2026-11-01", use=("counts",))
    full = crop(season, "2026-01-01", "2027-03-01", "2026-11-01")  # + ripeness scouting
    assert counted["rmse_kg"] < physics["rmse_kg"]
    assert full["rmse_kg"] < counted["rmse_kg"] / 2
    assert full["rmse_kg"] < 0.7 * full["mean_truth_kg"]
    assert full["coverage_2sd"] >= 0.8


def test_kg_per_bush_picked_is_not_read_as_the_crop_hanging():
    """Pickers work in rotation: a bush they pick carries all that ripened since its last
    round, many times the average bush. Only the kg removed may count, not kg per bush."""
    from coffwe.twin.crop import CropFilter

    few, many = CropFilter(), CropFilter()
    day = date(2026, 3, 10)
    for f in (few, many):
        f.run_day(day, {}, {"blossoms": [("B4-RB", 80)]})
    for k in range(320):  # through December's picking
        d = day + timedelta(days=k + 1)
        for f, bushes in ((few, 50), (many, 5000)):
            reg = [("B4-RB", bushes, 30.0)] if d.month in (12, 1) and d.weekday() < 5 else []
            f.run_day(d, {}, {"register": reg})
    a, b = few.estimate(d)["B4-RB"], many.estimate(d)["B4-RB"]
    assert a["hanging_kg"] == b["hanging_kg"]  # bushes covered changed nothing...
    picked = CropFilter()
    picked.run_day(day, {}, {"blossoms": [("B4-RB", 80)]})
    for k in range(320):
        picked.run_day(day + timedelta(days=k + 1), {}, {})
    assert picked.estimate(d)["B4-RB"]["hanging_kg"][0] > a["hanging_kg"][0]  # ...kg picked did


def test_the_twin_service_estimates_the_crop_from_postgres(db_run, tmp_path):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.sim.truth import TruthStore
    from coffwe.twin.runner import TwinRunner, TwinState
    from coffwe.twin.soilwater import SoilWaterFilter
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    r = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    r.s = TwinState(0, "x", None, SoilWaterFilter())
    with psycopg.connect(url) as c:
        r._crop_days(c, date(2026, 12, 10))  # replays the season from the March blossom
        c.commit()
        got = dict(
            c.execute(
                "SELECT entity, value FROM twin_state WHERE attribute = 'hanging_kg'"
                " AND time = '2026-12-11 00:00+05:30'"
            ).fetchall()
        )
    truth = TruthStore(db_run.run_dir).read("coffee_daily").reset_index()
    t = truth[truth.date == "2026-12-10"]
    t = dict(zip("crop:" + t.block_code + "-" + t.variety, t.ripe_kg + t.overripe_kg, strict=True))
    assert set(got) == set(t)
    est, tru = np.array([got[k] for k in t]), np.array(list(t.values()))
    # the estate-wide hanging crop within 40% (block by block it's rougher)
    assert abs(est.sum() - tru.sum()) < 0.4 * tru.sum()
