"""The stepped clock (Phase 5): who it waits for, and when."""

from datetime import datetime, timedelta
from types import SimpleNamespace

from coffwe.live.service import LiveEstate, twin_can_reach
from coffwe.sim.estate import IST_ZONE
from coffwe.twin import progress
from coffwe.twin.runner import ARRIVAL_LAG, MAX_HOURS_PER_TICK


def t(h, m=0):
    return datetime(2027, 1, 10, h, m, tzinfo=IST_ZONE)


def test_the_twin_can_close_an_hour_once_it_is_over_and_its_readings_had_time():
    assert twin_can_reach(t(2)) == t(1)  # (00:00-01:00 closed at 01:20; 01:00-02:00 not yet)
    assert twin_can_reach(t(2, 20)) == t(2)
    assert twin_can_reach(t(2, 19)) == t(1)
    # ...the same rule as the twin's own:
    for now in (t(5), t(5, 20), t(5, 45)):
        nxt = twin_can_reach(now)
        assert nxt - timedelta(hours=1) + timedelta(hours=1) + ARRIVAL_LAG <= now  # its last: due
        assert nxt + timedelta(hours=1) + ARRIVAL_LAG > now  # the next: not yet


def test_the_twin_reports_waiting_for_data_only_when_an_hour_was_due(monkeypatch):
    written = []

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, args):
            written.append(args)

    monkeypatch.setattr(progress.psycopg, "connect", lambda url: Conn())
    runner = SimpleNamespace(
        db_url="x", s=SimpleNamespace(next_hour=t(3), daily_done=None, run_id=1)
    )
    progress.report(runner, t(4), 0)  # (03:00-04:00 isn't due until 04:20)
    progress.report(runner, t(4, 30), 0)  # due, but it stopped: waiting for its readings
    progress.report(runner, t(4, 30), MAX_HOURS_PER_TICK)  # (stopped at its cap, not waiting)
    assert [w[2] for w in written] == [False, True, False]


def test_pausing_a_stepped_estate_holds_its_clock():
    live = LiveEstate.__new__(LiveEstate)
    live.stepped, live.hold = True, False
    live.status = lambda: {"held": live.hold}
    assert live.set_clock(running=False) == {"held": True}
    assert live.pace() is False  # (held: it doesn't move)
    live.set_clock(running=True)
    assert live.hold is False


def test_the_clock_doesnt_wait_for_a_day_the_twin_hasnt_closed(monkeypatch):
    """Seed 5151: the twin waited for a mast outage's readings (only the clock brings them)
    while the clock waited for the twin's daily work on that day -- a deadlock."""
    rows = {}

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, sql, args=None):
            return SimpleNamespace(fetchone=lambda: rows["twin"] if "twin_runs" in sql else (0,))

    from coffwe.live import service

    monkeypatch.setattr("psycopg.connect", lambda url: Conn())
    live = LiveEstate.__new__(LiveEstate)
    live.pg_url, live.mast_sent, live.wait_twin, live.wait_brains = "x", None, True, False
    now = datetime(2026, 12, 24, 4, tzinfo=IST_ZONE)
    day = now.date()
    # waiting for 23 Dec 22:00's readings, daily work done through the 22nd: don't wait for it
    rows["twin"] = (datetime(2026, 12, 23, 22, tzinfo=IST_ZONE), now, True, day - timedelta(days=2))
    assert live._waiting_for(now) is None
    # yesterday closed but its daily work not done: wait
    rows["twin"] = (twin_can_reach(now), now, False, day - timedelta(days=2))
    assert "daily" in live._waiting_for(now)
    assert service  # (module imported for the patch target)
