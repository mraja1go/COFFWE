"""Phase 4 M4a: the twin's soil-water filter, scored against the simulator's truth, and
the twin as its own service (reading only Postgres)."""

from datetime import date, datetime, timedelta

import numpy as np
import psycopg
import pytest

from coffwe.sim import engine
from coffwe.twin.evaluate import soil_water
from coffwe.twin.soilwater import SoilWaterFilter


@pytest.fixture(scope="module")
def dry_season(tmp_path_factory):
    """Jan-Mar 2026, seed 42: the dry season, with the estate's 20 Feb irrigation."""
    store = engine.run(seed=42, start=date(2026, 1, 1), days=90, root=tmp_path_factory.mktemp("sw"))
    return soil_water(store.run_dir, "2026-01-01", "2026-03-31", spinup_days=20)


def test_the_twin_beats_the_raw_probe_and_the_physics_alone(dry_season):
    r = dry_season
    assert r["rmse_twin"] < r["rmse_physics"]
    assert r["rmse_twin"] < r["rmse_probe"] / 3  # the probes' calibration bias is learnt
    assert r["rmse_twin"] < 0.006


def test_its_uncertainty_is_honest(dry_season):
    assert 0.8 <= dry_season["coverage_2sd"] <= 0.995


def test_it_notices_the_irrigation_nobody_told_it_about(dry_season):
    feb20 = [e for e in dry_season["events"] if str(e["at"])[:10] == "2026-02-20"]
    assert len(feb20) >= 6  # (8 blocks were irrigated, 30 mm each)
    assert all(e["kind"] == "water gain" and e["mm"] > 5 for e in feb20)
    other = [
        e for e in dry_season["events"] if str(e["at"])[:10] not in ("2026-02-20", "2026-03-10")
    ]
    assert len(other) <= 2


def test_a_silent_probe_leaves_its_block_less_certain():
    wx = {
        "rainfall": 0.0,
        "air_temperature": 22.0,
        "relative_humidity": 70.0,
        "solar_radiation": 300.0,
        "barometric_pressure": 875.0,
    }

    def probe_readings(f, skip=()):  # what each probe would read (the ensemble's own view)
        z = f.theta().mean(axis=0) + f.bias.mean(axis=0)
        return {b: [float(v)] for b, v in zip(list(f.estimate()), z, strict=True) if b not in skip}

    heard, silent = SoilWaterFilter(seed=3), SoilWaterFilter(seed=3)
    for _ in range(48):  # two days with every probe reporting, in both
        for f in (heard, silent):
            f.predict(wx)
            f.update(probe_readings(f))
    for _ in range(96):  # then, in one of them, B5's probe goes silent
        heard.predict(wx)
        heard.update(probe_readings(heard))
        silent.predict(wx)
        silent.update(probe_readings(silent, skip=("B5",)))
    i = 4  # B5

    def spreads(f):
        return f.theta()[:, i].std(), (f.theta()[:, i] + f.bias[:, i]).std()

    (th_heard, probe_heard), (th_silent, probe_silent) = spreads(heard), spreads(silent)
    # A probe pins down what it reads -- soil water *plus* its own bias -- so that's what
    # silence costs most; the soil water alone, only as much as the bias is known.
    assert probe_silent > 2 * probe_heard
    assert th_silent > th_heard


def test_the_twin_service_reads_postgres_and_writes_its_beliefs(db_run, tmp_path):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.runner import TwinRunner
    from coffwe.twin.worldstore import ensure_world
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    ensure_world(url)  # (the bushes' positions, for the per-bush twin; a reseed clears them)
    t0 = datetime.fromisoformat("2026-06-01T00:00:00+05:30")
    with psycopg.connect(url) as c:  # a few hours of readings, as ingestion would store them
        sensors = dict(c.execute("SELECT code, id FROM sensors").fetchall())
        c.execute("DELETE FROM sensor_readings")
        rows = []
        for k in range(4 * 6 + 3):  # (to 06:30: the feed 20 min past 05:00's hour)
            t = t0 + timedelta(minutes=15 * k)
            for b in ("B3", "B5"):
                v = 0.30 + 0.004 * ((k * 7) % 5 - 2)  # (a real probe's noise: a flat 0.30
                rows.append((sensors[f"FS-{b}-soil_moisture"], t, t + timedelta(seconds=5), v))
                # would rightly be diagnosed as stuck and quarantined -- M5)
            rows.append((sensors["WX-CORE-rainfall"], t, t + timedelta(seconds=5), 0.0))
        c.cursor().executemany(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value, quality,"
            " late, seq) VALUES (%s, %s, %s, %s, 'ok', false, 0)",
            rows,
        )
        c.execute(
            "INSERT INTO estate_clock (id, sim_time, wall_at, speed, running)"
            " VALUES (1, %s, now(), 1, false) ON CONFLICT (id) DO UPDATE SET"
            " sim_time = EXCLUDED.sim_time, wall_at = now(), speed = 1, running = false",
            (t0 + timedelta(hours=6, minutes=35),),
        )
        # the observed twin writes block:B5 soil_moisture for the same hour *first*: the
        # estimator's row must still go in (source is part of the key)
        c.execute(
            "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
            " VALUES (%s, 'block:B5', 'soil_moisture', 0.31, NULL, 'observed', 3)",
            (t0 + timedelta(hours=6),),
        )
    r = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    info = r.start()
    assert info["fresh"]
    n = r.tick()
    assert n == 6  # 00:00..05:00 processed (06:00 waits for its readings to arrive)
    with psycopg.connect(url) as c:
        got = c.execute(
            "SELECT value, sd FROM twin_state WHERE entity = 'block:B5' AND attribute ="
            " 'soil_moisture' AND source = 'estimated' ORDER BY time DESC LIMIT 1"
        ).fetchone()
    assert got is not None and got[1] > 0
    with psycopg.connect(url) as c:
        both = c.execute(
            "SELECT source FROM twin_state WHERE entity = 'block:B5' AND attribute ="
            " 'soil_moisture' AND time = %s ORDER BY source",
            (t0 + timedelta(hours=6),),
        ).fetchall()
    assert [s for (s,) in both] == ["estimated", "observed"]
    assert abs(got[0] - 0.30) < 0.06  # pulled toward the probe (bias still unknown)
    r.save()
    again = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    assert again.start()["fresh"] is False  # resumes from its checkpoint
    assert np.isclose(again.s.soil.theta().mean(), r.s.soil.theta().mean())


def test_the_twin_waits_for_the_feed_not_just_the_clock(db_run, tmp_path):
    """M9: deciding an hour by the clock alone closed hours before their readings arrived
    (at high speed, or after the clock raced ahead of the feed), and the soil-water twin
    drifted, confident and wrong. An hour waits until the feed itself is past it -- or the
    mast has been silent for MAX_WAIT."""
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.runner import MAX_WAIT, TwinRunner
    from coffwe.twin.worldstore import ensure_world
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    ensure_world(url)  # (the bushes' positions, for the per-bush twin; a reseed clears them)
    t0 = datetime.fromisoformat("2026-06-01T00:00:00+05:30")

    def clock(c, at):
        c.execute(
            "INSERT INTO estate_clock (id, sim_time, wall_at, speed, running)"
            " VALUES (1, %s, now(), 1, false) ON CONFLICT (id) DO UPDATE SET"
            " sim_time = EXCLUDED.sim_time, wall_at = now(), speed = 1, running = false",
            (at,),
        )

    with psycopg.connect(url) as c:
        sensors = dict(c.execute("SELECT code, id FROM sensors").fetchall())
        c.execute("DELETE FROM sensor_readings")
        rows = []
        for k in range(4 * 12):  # 12 hours measured...
            t = t0 + timedelta(minutes=15 * k)
            late = timedelta(seconds=5) if k < 4 * 3 else timedelta(hours=30)  # ...3 delivered
            rows.append((sensors["WX-CORE-rainfall"], t, t + late, 0.0))
            rows.append(
                (sensors["FS-B3-soil_moisture"], t, t + late, 0.30 + 0.004 * ((k * 7) % 5 - 2))
            )
        c.cursor().executemany(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value, quality,"
            " late, seq) VALUES (%s, %s, %s, %s, 'ok', false, 0)",
            rows,
        )
        clock(c, t0 + timedelta(hours=5))  # the clock is 5 h on; the feed has reached 02:45
    r = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    r.start()
    assert r.tick() == 2  # 00:00 and 01:00 (the feed is 20 min past them); 02:00 waits
    with psycopg.connect(url) as c:
        clock(c, t0 + timedelta(hours=3) + MAX_WAIT)  # the mast silent for MAX_WAIT past 02:00
    assert r.tick() >= 1  # ...so 02:00 goes ahead without it
