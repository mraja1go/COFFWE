"""The twin's service loop, reporting where it has got to (for the stepped clock, Phase 5).

It runs the estimators exactly as TwinRunner.run() does, and after each look writes the twin's
progress to its twin_runs row: the first hour not yet processed, the estate time it looked at,
whether it is waiting for readings that only the clock can bring, and the last day its daily
estimators ran. The live estate's stepped clock moves on only when the twin has done every hour
it can. (It lives apart from runner.py, which is part of the twin's fingerprint: plumbing
mustn't make a running twin start over.)
"""

import os
import time
from datetime import timedelta

import psycopg

from coffwe.twin.runner import ARRIVAL_LAG, DATA_WAIT_S, MAX_HOURS_PER_TICK, TwinRunner

POLL_S = float(os.environ.get("COFFWE_POLL_S", 1.0))  # (the stepped clock sets 0.05)


def report(runner: TwinRunner, seen, done: int) -> None:
    """Write the twin's progress. `seen`: the estate time read before the look (tick() saw at
    least this). It stopped short of an hour that was due -- not for want of time, nor its cap
    on hours per look -- so it is waiting for that hour's readings."""
    s = runner.s
    due = s.next_hour + timedelta(hours=1) + ARRIVAL_LAG
    blocked = done < MAX_HOURS_PER_TICK and due <= seen
    with psycopg.connect(runner.db_url) as c:
        c.execute(
            "UPDATE twin_runs SET next_hour = %s, seen = %s, blocked = %s, daily_done = %s"
            " WHERE id = %s",
            (s.next_hour, seen, blocked, s.daily_done, s.run_id),
        )


def run(runner: TwinRunner, poll_s: float = POLL_S) -> None:
    info = runner.start(wait_s=DATA_WAIT_S)
    how = "fresh" if info["fresh"] else "resumed"
    print(f"twin: run {info['run_id']} {how}, from {info['from']}", flush=True)
    last = None
    try:
        while True:
            with psycopg.connect(runner.db_url) as c:
                seen = c.execute("SELECT estate_now()").fetchone()[0]
            done = runner.tick()
            state = (runner.s.next_hour, seen, runner.s.daily_done)
            if done or state != last:
                report(runner, seen, done)
                last = state
            if not done:
                time.sleep(poll_s)
    finally:
        runner.save()
