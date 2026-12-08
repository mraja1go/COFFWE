"""Phase 4 M5b: entity alerts from the twin's estimates and the estate's records, checked
against the truth over a season."""

import math
from datetime import date, timedelta

import pandas as pd
import psycopg
import pytest


@pytest.fixture(scope="module")
def season_alerts(db_run, tmp_path_factory):
    """Replay the twin's daily step over the season on coffwe_test; return its alerts."""
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.runner import TwinRunner, TwinState
    from coffwe.twin.soilwater import SoilWaterFilter
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    r = TwinRunner(url, checkpoint=tmp_path_factory.mktemp("al") / "twin.pkl")
    r.s = TwinState(0, "x", None, SoilWaterFilter())
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM twin_alerts")
        c.execute("DELETE FROM twin_events")
        day = date(2026, 11, 26)
        while day <= date(2027, 3, 31):
            for hour in range(24):  # the soil filter's hours: plain dry-season weather
                sun = max(0.0, 900 * math.sin(math.pi * (hour - 6) / 12))
                r.s.soil.predict(
                    {
                        "rainfall": 0.0,
                        "air_temperature": 22.0,
                        "relative_humidity": 60.0,
                        "solar_radiation": sun,
                        "barometric_pressure": 875.0,
                    }
                )
            r._daily(c, day)
            day += timedelta(days=1)
        c.commit()
        rows = c.execute(
            "SELECT entity, kind, category, severity, raised_at, resolved_at, detail"
            " FROM twin_alerts"
        ).fetchall()
    return pd.DataFrame(
        rows,
        columns=["entity", "kind", "category", "severity", "raised_at", "resolved_at", "detail"],
    )


def test_every_breakdown_is_alerted_within_a_day(season_alerts, db_run):
    from coffwe.sim.truth import TruthStore

    ev = TruthStore(db_run.run_dir).read("asset_events").reset_index()
    fails = ev[(ev.event_type == "failure") & (ev.day >= "2026-11-26") & (ev.day <= "2027-03-30")]
    assert len(fails)
    broken = season_alerts[season_alerts.kind == "broken down"]
    for f in fails.itertuples():
        hit = broken[
            (broken.entity == f"asset:{f.asset_code}")
            & (
                broken.raised_at.dt.tz_convert("Asia/Kolkata").dt.date
                <= f.day.date() + timedelta(days=1)
            )
        ]
        assert len(hit), f"no alert for {f.asset_code} failing on {f.day.date()}"
    assert all(d.get("order", {}).get("action") == "service" for d in broken.detail)


def test_low_stores_alerts_point_at_colonies_that_really_ran_low(season_alerts, db_run):
    from coffwe.sim.truth import TruthStore

    hd = TruthStore(db_run.run_dir).read("hive_daily").reset_index()
    hd["day"] = pd.to_datetime(hd.day).dt.date
    low = season_alerts[season_alerts.kind == "stores low"]
    assert len(low)
    good = 0
    for a in low.itertuples():
        d0 = a.raised_at.tz_convert("Asia/Kolkata").date()
        h = hd[
            (hd.hive_code == a.entity.split(":")[1])
            & (hd.day >= d0 - timedelta(days=1))
            & (hd.day <= d0 + timedelta(days=7))
        ]
        good += bool(len(h)) and h.stores_kg.min() < 1.0
    assert good / len(low) >= 0.7
    assert all(d["order"]["do"] == "feed" for d in low.detail)


def test_mastitis_shows_up_as_a_milk_drop_alert(season_alerts):
    drops = season_alerts[season_alerts.kind == "milk drop"]
    assert {"animal:C02", "animal:C05", "animal:C06"} <= set(drops.entity)


def test_dry_blocks_and_overripe_cherry_come_with_the_right_orders(season_alerts):
    dry = season_alerts[season_alerts.kind == "drying"]
    assert len(dry) and all(d["order"]["action"] == "irrigate" for d in dry.detail)
    over = season_alerts[season_alerts.kind == "over-ripe"]
    assert len(over) and all(d["order"]["action"] == "pick" for d in over.detail)
    months = over.raised_at.dt.tz_convert("Asia/Kolkata").dt.month
    assert set(months) <= {11, 12, 1, 2, 3}  # (only in the harvest)
