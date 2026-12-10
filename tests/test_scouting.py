"""Phase 4 M8: machine scouting -- the drone and rover in the simulator, their uploads, and
the twin's processing stage (match, de-duplicate, threshold, calibrate)."""

from datetime import date, datetime, timedelta

import numpy as np
import psycopg
import pytest

from coffwe.feed.ingest import psycopg_url
from coffwe.sim.estate import IST_ZONE, SPINUP_START, Estate
from coffwe.sim.scouting import rust_class, visibility

START = date(2027, 1, 4)  # (a Monday, inside the test database's human scouting records)


@pytest.fixture(scope="module")
def fleet_run():
    """Three weeks of an estate scouted by people and machines (from a short spin-up)."""
    e = Estate(42, SPINUP_START, True)
    t0 = datetime.combine(START, datetime.min.time(), tzinfo=IST_ZONE)
    e.controls.add("policy", {"scouting_mode": "both"}, t0, None, e.now, "test")
    for _ in range((START - SPINUP_START).days + 21):
        e.step_day()
    return e


def test_the_fleet_only_works_when_asked(fleet_run):
    plain = Estate(42, SPINUP_START, True)
    for _ in range(3):
        plain.step_day()
    assert plain.fleet.detections == []
    assert len(fleet_run.fleet.detections) > 0


def test_the_drone_surveys_every_coffee_bush_each_week(fleet_run):
    f = fleet_run.fleet
    drone = [d for d in f.detections if d["kind"] == "drone"]
    week1 = {
        d["true_tag"] for d in drone if START <= d["measured_at"].date() < START + timedelta(days=7)
    }
    assert len(week1) == len(f.route) == int(fleet_run.plants.is_coffee.sum())
    assert all(d["tag"] is None for d in drone[:100])  # (it can't read tags)
    gps = np.array([np.hypot(d["x"] - fleet_run.plants.x[0], 0) for d in drone[:1]])
    assert np.isfinite(gps).all()


def test_the_rover_sees_closer_than_the_drone(fleet_run):
    ds = [d for d in fleet_run.fleet.detections if d["true_alive"] and not d["dead"]]

    def caught(kind):
        sick = [
            d for d in ds if d["kind"] == kind and rust_class(np.array([d["true_rust"]]))[0] >= 2
        ]
        return np.mean([(d["rust_class"] or 0) >= 1 for d in sick]) if sick else None

    rover = [d for d in fleet_run.fleet.detections if d["kind"] == "rover"]
    assert rover and all(d["tag"] for d in rover)
    assert fleet_run.fleet.rover_ok[
        [np.flatnonzero(fleet_run.plants.tag == d["tag"])[0] for d in rover[:50]]
    ].all()
    c_drone, c_rover = caught("drone"), caught("rover")
    if c_drone is not None and c_rover is not None:
        assert c_rover > c_drone


def test_shade_hides_bushes_from_the_drone():
    v = visibility(np.array([0.0, 50.0, 100.0]))
    assert v[0] == 1.0 and v[0] > v[1] > v[2] >= 0.35


def test_people_stop_walking_only_in_machines_mode():
    e = Estate(42, SPINUP_START, True)
    t0 = datetime.combine(START, datetime.min.time(), tzinfo=IST_ZONE)
    e.controls.add("policy", {"scouting_mode": "machines"}, t0, None, e.now, "test")
    for _ in range((START - SPINUP_START).days + 8):
        e.step_day()
    walked = [s for s in e.plants.scouting if s["day"] >= START and s["observer"].startswith("W")]
    assert not walked  # (pickers still report dead bushes they pass)
    assert any(d["kind"] == "drone" for d in e.fleet.detections)


def test_uploads_never_carry_the_answer_key(fleet_run):
    from coffwe.feed.schema import ScoutBatch
    from coffwe.live.feed import _scout_payload

    d = fleet_run.fleet.detections[0]
    payload = _scout_payload(d)
    assert not [k for k in payload if k.startswith("true_")]
    ScoutBatch(device=d["device"], kind=d["kind"], sent_at=d["measured_at"], detections=[payload])


# --- the processing stage, on the test database ---------------------------------------------


@pytest.fixture
def db(db_run):
    from coffwe.twin.worldstore import ensure_world
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    ensure_world(url)  # (the bushes' positions; a batch run's reseed clears them)
    yield url
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM plant_detections")
        c.execute("DELETE FROM scout_labels")
        c.execute("DELETE FROM twin_plants")
        c.execute("DELETE FROM plant_observations WHERE source <> 'person'")
        c.commit()


def test_processing_matches_dedupes_thresholds_and_calibrates(db, fleet_run):
    from coffwe.live.feed import SCOUT_FIELDS
    from coffwe.twin.scoutproc import ScoutProcessor

    def in_week(d):
        return START <= d["measured_at"].date() < START + timedelta(days=7)

    drone = [d for d in fleet_run.fleet.detections if d["kind"] == "drone" and in_week(d)]
    rover = [d for d in fleet_run.fleet.detections if d["kind"] == "rover" and in_week(d)]
    week = drone[:5000] + rover + [drone[0] | {"id": 10**9}]  # (and one sent twice)
    t_rx = datetime.combine(START + timedelta(days=8), datetime.min.time(), tzinfo=IST_ZONE)
    with psycopg.connect(db) as c:
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO plant_detections (device, seq, kind, measured_at, received_at, tag,"
                " x, y, dead, rust_class, defoliation, stress, ripe_share, bored_of_30,"
                " ripe_of_50, confidence)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (d["device"], d["id"], d["kind"], d["measured_at"], t_rx - timedelta(hours=1))
                    + tuple(d.get(k) for k in SCOUT_FIELDS)
                    for d in week
                ],
            )
        c.commit()
        p = ScoutProcessor()
        n = p.process(c, t_rx)
        c.commit()
        marks = c.execute("SELECT seq, status, matched_tag FROM plant_detections").fetchall()
    truth = {d["id"]: d["true_tag"] for d in week}
    used = [(s, t) for s, st, t in marks if st in ("used", "low")]
    right = np.mean([truth[s] == t for s, t in used])
    assert n == len(used) and right > 0.9  # (GPS error 0.6 m between bushes ~2 m apart)
    assert p.stats["duplicate"] >= 1
    assert all(st in ("used", "low", "duplicate", "unmatched") for _, st, _ in marks)
    assert p.stats["calibration_pairs"] > 0 and p.agree


def test_the_per_plant_twin_believes_what_close_looks_say(db):
    from coffwe.twin.plantwin import PlantTwin

    day = START
    with psycopg.connect(db) as c:
        pt = PlantTwin()
        pt._setup(c)
        sick, shaded, quiet = pt.tags[100], pt.tags[5000], pt.tags[9000]
        rows = [
            (day, sick, "ROVER-01", "alive", 3, None, "rover", 0.9),
            (day, shaded, "DRONE-01", "alive", 0, None, "drone", 0.33),
        ]
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO plant_observations (day, tag, observer, seen, rust_class, bored_of_30,"
                " source, confidence) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )
        before = pt.estimates()["p_rust2"].copy()
        pt.daily(c, day)
        after = pt.estimates()["p_rust2"]
        k = pt._index
        assert after[k[sick]] > 0.6 > before[k[sick]]
        # a shaded drone's "no rust" is no evidence: that bush only drifts like the unseen one
        assert abs(after[k[shaded]] - after[k[quiet]]) < 0.05
        got = c.execute("SELECT count(*), max(p_rust2) FROM twin_plants").fetchone()
        assert got[0] == len(pt.tags) and got[1] > 0.6
        c.rollback()


def test_the_scouting_score_grades_machines_against_the_answer_key(db, fleet_run):
    from coffwe.live.feed import SCOUT_FIELDS
    from coffwe.sim.db import write_scout
    from coffwe.twin.scoutproc import ScoutProcessor
    from coffwe.twin.views import scouting_score

    two_days = [
        d
        for d in fleet_run.fleet.detections
        if START <= d["measured_at"].date() < START + timedelta(days=2)
    ]
    week = [d for d in two_days if d["kind"] == "drone"][:6000] + [
        d for d in two_days if d["kind"] == "rover"
    ]
    t_rx = datetime.combine(START + timedelta(days=3), datetime.min.time(), tzinfo=IST_ZONE)
    with psycopg.connect(db) as c:
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO plant_detections (device, seq, kind, measured_at, received_at, tag,"
                " x, y, dead, rust_class, defoliation, stress, ripe_share, bored_of_30,"
                " ripe_of_50, confidence)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                [
                    (d["device"], d["id"], d["kind"], d["measured_at"], t_rx - timedelta(hours=1))
                    + tuple(d.get(k) for k in SCOUT_FIELDS)
                    for d in week
                ],
            )
        c.commit()
        ScoutProcessor().process(c, t_rx)
        c.commit()
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    from tests.conftest import _test_db_url

    fake = type("E", (), {"fleet": type("F", (), {"detections": week})()})()
    with Session(create_engine(_test_db_url())) as session:
        write_scout(session, fake, lambda d: True)
        session.commit()
    s = scouting_score(db, t_rx, days=30)
    kinds = {x["kind"]: x for x in s["devices"]}
    assert kinds["drone"]["matched_right"] > 0.9 and kinds["drone"]["detections"] > 0
    assert kinds["rover"]["matched_right"] == 1.0
    assert sum(s["processing"].values()) == len(week)
