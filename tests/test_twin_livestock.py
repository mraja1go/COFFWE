"""Phase 4 M4c: cows and hives in the twin -- milk, weight, colony strength and stores."""

from datetime import date, timedelta

import psycopg
import pytest

from coffwe.twin.evaluate import livestock


@pytest.fixture(scope="module")
def scored(db_run):
    return livestock(db_run.run_dir)


def test_hives_beat_the_last_inspection(scored):
    assert scored["stores_rmse_kg"] < 0.6 * scored["stores_naive_rmse_kg"]
    assert scored["strength_rmse"] < scored["strength_naive_rmse"]
    assert scored["stores_coverage_2sd"] >= 0.85


def test_milk_forecasts_are_as_good_as_the_day_to_day_noise_allows(scored):
    # (each milking varies ~8% at random: no forecast beats that floor by much)
    assert scored["milk_rmse_l"] <= 1.1 * scored["milk_naive_rmse_l"]
    assert scored["weight_rmse_kg"] < 10


def test_every_mastitis_shows_up_as_a_milk_drop_and_nothing_else_does(scored, db_run):
    from coffwe.sim.truth import TruthStore

    h = TruthStore(db_run.run_dir).read("cattle_health_events").reset_index()
    cases = h[(h.event_type == "illness") & h.subject.str.contains("mastitis")]
    drops = scored["milk_drops"]
    for case in cases.itertuples():
        found = [
            e
            for e in drops
            if e["entity"] == f"animal:{case.cattle_code}"
            and timedelta(0) <= e["at"] - case.day.date() <= timedelta(days=3)
        ]
        assert found, f"missed {case.cattle_code} on {case.day.date()}"
    assert len(drops) == len(cases)  # one event per episode, no false alarms


def test_the_twin_service_follows_the_herd_and_the_apiary(db_run, tmp_path):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.runner import TwinRunner, TwinState
    from coffwe.twin.soilwater import SoilWaterFilter
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    r = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    r.s = TwinState(0, "x", None, SoilWaterFilter())
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM twin_events")
        day = date(2026, 11, 26)
        while day <= date(2026, 12, 12):
            r._livestock_day(c, day, wx_day=0.0)
            day += timedelta(days=1)
        c.commit()
        kinds = dict(
            c.execute(
                "SELECT split_part(entity, ':', 1), count(DISTINCT entity) FROM twin_state"
                " WHERE time = '2026-12-13 00:00+05:30' AND source = 'estimated'"
                " AND (entity LIKE 'animal:%%' OR entity LIKE 'hive:%%') GROUP BY 1"
            ).fetchall()
        )
        drops = c.execute(
            "SELECT entity, (detail->>'days')::int FROM twin_events WHERE kind = 'milk drop'"
        ).fetchall()
    assert kinds.get("animal", 0) >= 8 and kinds.get("hive", 0) >= 15
    # the late-November mastitis: one episode, about a week (withdrawal + recovery)
    c02 = [days for entity, days in drops if entity == "animal:C02"]
    assert len(c02) == 1 and 5 <= c02[0] <= 8
