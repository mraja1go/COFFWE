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


def test_a_feeding_in_the_log_adds_to_the_hives_stores(db_run):
    import numpy as np

    from coffwe.twin.livestock import LivestockFilter

    fed, unfed = LivestockFilter(seed=3), LivestockFilter(seed=3)
    for f in (fed, unfed):
        f.colony("HV-03", frames=4.0, stores=0.3)
    day = date(2027, 2, 6)
    fed.hive_day(day, 0.0, 0.0, {}, {"HV-03": 1.0})
    unfed.hive_day(day, 0.0, 0.0, {})
    diff = fed.hives["HV-03"].stores.mean() - unfed.hives["HV-03"].stores.mean()
    assert np.isclose(diff, 1.0, atol=0.05)  # (same draws otherwise: the syrup is the difference)


def test_the_twin_reads_the_feeding_log_and_checks_feed_orders(db_run, tmp_path):
    from psycopg.types.json import Jsonb

    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.reconcile import reconcile_day
    from coffwe.twin.runner import TwinRunner, TwinState
    from coffwe.twin.soilwater import SoilWaterFilter
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    day = date(2026, 12, 2)
    stores = {}
    for log in (False, True):
        r = TwinRunner(url, checkpoint=tmp_path / f"t{log}.pkl")
        r.s = TwinState(0, "x", None, SoilWaterFilter())
        with psycopg.connect(url) as c:
            c.execute("DELETE FROM hive_feedings")
            c.execute("DELETE FROM control_log")
            c.execute("DELETE FROM twin_events")
            if log:
                hid = c.execute("SELECT id FROM hives WHERE code = 'HV-03'").fetchone()[0]
                c.execute(
                    "INSERT INTO hive_feedings (fed_on, hive_id, sugar_kg, reason)"
                    " VALUES (%s, %s, 1.0, 'your order')",
                    (day, hid),
                )
            c.execute(
                "INSERT INTO control_log (control_id, side, kind, params, start_at, created_at,"
                " status, result) VALUES (1, 'manage', 'order', %s, %s, %s, 'done', '{}')",
                (
                    Jsonb({"action": "hive", "do": "feed", "hive": "HV-03", "kg": 1.0}),
                    f"{day} 10:00+05:30",
                    f"{day} 09:00+05:30",
                ),
            )
            r._livestock_day(c, date(2026, 11, 28), wx_day=0.0)  # (Saturday: the inspections)
            r._livestock_day(c, day, wx_day=0.0)
            reconcile_day(c, day)
            check = c.execute(
                "SELECT status FROM twin_events WHERE kind = 'order check'"
                " AND entity = 'hive:HV-03'"
            ).fetchone()
            c.execute("DELETE FROM control_log")
            c.execute("DELETE FROM hive_feedings")
        stores[log] = (float(r.s.livestock.hives["HV-03"].stores.mean()), check[0])
    assert stores[True][0] - stores[False][0] > 0.8  # the twin counted the syrup
    assert stores[True][1] == "matched" and stores[False][1] == "not done"
