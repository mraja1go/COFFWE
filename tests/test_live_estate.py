"""Phase 4 M3a: the living estate -- bootstrap to "today", stepping on the clock, writing
each finished day to Postgres, checkpoint/resume, clock control.

Bootstrapping re-seeds whatever database it is given, so these tests get a throwaway
database of their own (coffwe_live_test), created and migrated here."""

import os
import subprocess
from datetime import date, datetime, timedelta

import psycopg
import pytest
from sqlalchemy.engine import make_url

from coffwe.live.clock import LiveClock
from coffwe.live.service import LiveEstate
from coffwe.sim.estate import IST_ZONE, SPINUP_START, Estate

DB = "coffwe_live_test"
START = datetime(2026, 12, 3, 10, 30, tzinfo=IST_ZONE)


@pytest.fixture(scope="module")
def db_url():
    from tests.conftest import _test_db_url

    url = make_url(_test_db_url()).set(database=DB).render_as_string(hide_password=False)
    admin = make_url(_test_db_url()).set(database="postgres", drivername="postgresql")
    try:
        with psycopg.connect(admin.render_as_string(hide_password=False), autocommit=True) as c:
            c.execute(f"DROP DATABASE IF EXISTS {DB} WITH (FORCE)")
            c.execute(f"CREATE DATABASE {DB}")
    except psycopg.Error as exc:
        pytest.skip(f"can't create {DB}: {exc}")
    subprocess.run(
        ["uv", "run", "alembic", "upgrade", "head"],
        env={**os.environ, "DATABASE_URL": url},
        check=True,
        capture_output=True,
    )
    return url


@pytest.fixture(scope="module")
def live(db_url, tmp_path_factory):
    # sensors=False: never publish into whatever broker happens to be running (the dev one)
    le = LiveEstate(
        db_url, checkpoint=tmp_path_factory.mktemp("live") / "estate.pkl", sensors=False
    )
    le.start(fresh=True, speed=3600, until=START)
    return le


def q(live, sql, *args):
    with psycopg.connect(live.pg_url) as c:
        return c.execute(sql, args).fetchone()


def test_bootstrap_writes_history_up_to_today_and_simulates_this_morning(live):
    s = live.s
    assert s.written_through == date(2026, 12, 3)  # 1 Jan .. 2 Dec are in Postgres
    # hours 00..12 done: up to 10:30 plus the sensors' two-hour lookahead
    assert s.estate.now == datetime(2026, 12, 3, 13, tzinfo=IST_ZONE)
    assert s.feed is not None and s.feed.stats["scheduled"] > 0  # the sensors' recent past
    assert q(live, "SELECT max(occurred_on) FROM cattle_health_events")[0] <= date(2026, 12, 2)
    assert q(live, "SELECT max(time) FROM entity_state")[0].astimezone(IST_ZONE).date() == date(
        2026, 12, 2
    )
    # the database clock agrees with the estate's
    assert q(live, "SELECT running, speed FROM estate_clock") == (True, 3600.0)


def test_ticks_write_each_finished_day_like_the_batch_run(live):
    live.s.clock.set(sim=datetime(2026, 12, 5, 6, tzinfo=IST_ZONE), running=False)
    while live.s.estate.now < live.s.clock.now():
        live.tick()
    assert live.s.written_through == date(2026, 12, 5)
    # the same days, simulated straight through in one Estate, recorded the same things
    straight = Estate(42, SPINUP_START)
    straight.step_until(datetime(2026, 12, 5, tzinfo=IST_ZONE))
    for day in (date(2026, 12, 3), date(2026, 12, 4)):
        milk = sum(m["litres"] for m in straight.cattle.milkings if m["day"] == day)
        assert float(q(live, "SELECT sum(litres) FROM milkings WHERE milked_on = %s", day)[0]) == (
            pytest.approx(milk)
        )
        workers = sum(1 for r in straight.worker_rows if r["day"] == day)
        n = q(
            live,
            "SELECT count(*) FROM entity_state WHERE entity LIKE 'worker:%%'"
            " AND (time AT TIME ZONE 'Asia/Kolkata')::date = %s",
            day,
        )[0]
        assert n == workers
        # (picking differs from the batch run on purpose: in the live estate the agents pick,
        # crews sent at dawn -- so the DB must match the live estate's own harvest book)
        own = live.s.estate.harvest.batches
        picked = sum(b.cherry_kg for b in own if b.harvested_on == day)
        got = q(
            live,
            "SELECT coalesce(sum(cherry_kg), 0) FROM harvest_batches WHERE harvested_on = %s",
            day,
        )
        assert float(got[0]) == pytest.approx(picked, abs=0.01)
    # batches move on after they're first written (pulped, dried, stored...)
    statuses = {b.code: b.status for b in live.s.estate.harvest.batches}
    with psycopg.connect(live.pg_url) as c:
        for code, status in c.execute("SELECT code, status FROM harvest_batches"):
            if code in statuses:
                assert status == statuses[code], code


def test_a_requeen_order_reaches_the_books(live):
    """A requeened colony's new queen must be writable -- a schema mismatch once stalled
    the live day writer for days (every later record silently stuck)."""
    e = live.s.estate
    hive = next(c.hive_code for c in e.bees.living())
    at = e.now.replace(hour=0, minute=0) + timedelta(days=1)
    live.add_control("order", {"action": "hive", "do": "requeen", "hive": hive}, start=at)
    live.s.clock.set(sim=at + timedelta(days=1, hours=1), running=False)
    while live.s.estate.now < live.s.clock.now():
        live.tick()
    assert live.s.written_through >= at.date() + timedelta(days=1)
    got = q(
        live,
        "SELECT q.origin FROM queens q JOIN bee_colonies c ON c.id = q.colony_id"
        " JOIN hives h ON h.id = c.hive_id WHERE h.code = %s AND q.introduced_on = %s",
        hive,
        at.date(),
    )
    assert got == ("requeened",)


def test_resume_continues_exactly_where_it_stopped(live, db_url):
    live.save()
    before = (live.s.estate.now, live.s.written_through)
    again = LiveEstate(db_url, checkpoint=live.checkpoint, sensors=False)
    info = again.start()
    assert info["start"] == "resumed"
    assert (again.s.estate.now, again.s.written_through) == before
    assert again.s.clock.now() == again.s.estate.now  # it slept; it didn't skip time
    rows = q(again, "SELECT count(*) FROM milkings")[0]
    again.s.clock.set(sim=again.s.estate.now + timedelta(days=1), running=False)
    while again.s.estate.now < again.s.clock.now():
        again.tick()
    added = q(again, "SELECT count(*) FROM milkings")[0] - rows
    assert 0 < added <= 2 * 12  # one more day of milkings, no duplicates of earlier days


def test_clock_speed_and_pause():
    t0 = datetime(2026, 12, 1, 9, tzinfo=IST_ZONE)
    c = LiveClock(t0, anchor_wall=1000.0, speed=60)
    assert c.now(wall=1010.0) == t0 + timedelta(minutes=10)
    c.running = False
    assert c.now(wall=5000.0) == t0
    with pytest.raises(ValueError):
        c.set(speed=10**7)
