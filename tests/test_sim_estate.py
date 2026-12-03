"""Phase 4 M3: the simulation as a steppable Estate -- same results as the season loop,
checkpoint/resume exactness, and the regression fingerprints."""

import pickle
from datetime import date, datetime, time, timedelta

import numpy as np

from coffwe.sim import fingerprint
from coffwe.sim.estate import EVENTS_START, IST_ZONE, Estate


def test_the_season_is_unchanged(db_run):
    """The shared seed-42 season matches the recorded fingerprints byte for byte. If the
    simulation was changed on purpose, re-record: python -m coffwe.sim fingerprint --write"""
    assert fingerprint.compare(db_run) == []


def snapshot(e: Estate) -> dict:
    return {
        "day": e.day,
        "soil": e.soil.soil.copy(),
        "coffee": [(r["block_code"], r["variety"], r["ripe_kg"]) for r in e.coffee_rows[-15:]],
        "rust": e.plants.rust.copy(),
        "alive": e.plants.alive.copy(),
        "batches": [(b.code, b.cherry_kg) for b in e.harvest.batches],
        "herd": {k: a.weight_kg for k, a in e.cattle.herd.items()} if e.cattle else None,
        "next": e.machines.rng.random(),  # the random streams continue identically too
    }


def test_checkpoint_and_resume_is_exact():
    start = EVENTS_START - timedelta(days=10)
    straight = Estate(seed=7, start=start)
    for _ in range(25):
        straight.step_day()

    paused = Estate(seed=7, start=start)
    for _ in range(12):
        paused.step_day()
    for _ in range(5):
        paused.step_hour()  # stop mid-day, too
    resumed = pickle.loads(pickle.dumps(paused))
    resumed.step_until(datetime.combine(start + timedelta(days=25), time(0), tzinfo=IST_ZONE))

    a, b = snapshot(straight), snapshot(resumed)
    assert a["day"] == b["day"] == start + timedelta(days=25)
    assert np.array_equal(a["soil"], b["soil"]) and np.array_equal(a["rust"], b["rust"])
    assert np.array_equal(a["alive"], b["alive"])
    assert a["coffee"] == b["coffee"] and a["batches"] == b["batches"] and a["herd"] == b["herd"]
    assert a["next"] == b["next"]


def test_step_until_never_runs_past_now():
    e = Estate(seed=3, start=date(2026, 3, 1))
    t = datetime(2026, 3, 2, 14, 30, tzinfo=IST_ZONE)
    ran = e.step_until(t)
    assert ran == 24 + 15  # hours 00..14 of 2 March start before 14:30
    assert e.now == datetime(2026, 3, 2, 15, tzinfo=IST_ZONE) and e.now > t
    assert e.step_until(t) == 0
