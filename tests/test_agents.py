"""Phase 4 M3e: the working estate -- paths, agents (picking decides the harvest),
routines, trackers, and what the twin knows of positions."""

import copy
from collections import deque
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from coffwe.sim.agents import BREAKS, REPICK_DAYS, AgentWorld
from coffwe.sim.estate import IST_ZONE, Estate
from coffwe.sim.paths import length, pathnet
from coffwe.twin import world as W


@pytest.fixture(scope="module")
def estate_before():
    """Seed 42, simulated to the dawn of a December picking day (no agents yet)."""
    e = Estate(seed=42, start=date(2026, 1, 1))
    e.step_until(datetime(2026, 12, 7, tzinfo=IST_ZONE))
    return e


@pytest.fixture(scope="module")
def worked(estate_before):
    """The same estate worked by agents for one whole day."""
    e = copy.deepcopy(estate_before)
    e.agents = AgentWorld(e)
    for a in e.agents.agents.values():  # keep the whole day's tracks (live keeps 6 h)
        a.track = deque(maxlen=24 * 60)
    e.step_day()
    return e


def at_ms(day: date, hh: int, mm: int = 0) -> int:
    return int(datetime(day.year, day.month, day.day, hh, mm, tzinfo=IST_ZONE).timestamp() * 1000)


def pos_at(agent, t_ms):
    pts = [p for p in agent.track if p[0] <= t_ms]
    return pts[-1] if pts else None


def test_routes_stay_on_the_estate_and_off_the_water(worked):
    net = pathnet()
    hub = worked.agents.hub
    r = net.route(hub["door:HOUSING"], hub["collect:B10"])
    straight = np.hypot(r[-1][0] - r[0][0], r[-1][1] - r[0][1])
    assert length(r) >= straight - 1e-6
    xs, ys = np.array([p[0] for p in r]), np.array([p[1] for p in r])
    assert not W.point_in_polygon(xs, ys, W.reservoir()).any()
    inside = W.point_in_polygon(xs, ys, W.estate_boundary())
    assert inside.mean() > 0.95  # (the gate lane is the only way out)


def test_the_pickers_baskets_are_the_harvest_book(worked):
    day = date(2026, 12, 7)
    batches = [b for b in worked.harvest.batches if b.harvested_on == day]
    assert batches
    weighed = sum(w["kg"] for w in worked.agents.weighings)
    assert sum(b.field_kg for b in batches) == pytest.approx(weighed, abs=0.05)
    recs = [
        r
        for r in worked.agents.records
        if r["date"] == day.isoformat() and r.get("job") == "picking"
    ]
    assert recs and sum(r["kg"] for r in recs) == pytest.approx(weighed, abs=0.05)
    for r in recs:
        assert r["started"] and r["ended"] and r["worked_min"] > 300
        # (a picker still carrying a basket when a break starts loses those minutes to the walk)
        assert 60 <= r["break_min"] <= sum(e - s for s, e, _ in BREAKS)


def test_picking_takes_cherry_off_the_bushes_and_the_block(estate_before, worked):
    day = date(2026, 12, 7)
    for b in [b for b in worked.harvest.batches if b.harvested_on == day]:
        unit = f"{b.block_code}-{b.variety}"
        before = estate_before.coffee.unit(unit)
        after = worked.coffee.unit(unit)
        # what came off the branches is at least what was picked (some ripens / falls too)
        assert float(before.pool.sum()) - float(after.pool.sum()) >= 0 or b.field_kg == 0
    picked = [j for j, d in worked.agents.picked_on.items() if d == day]
    assert len(picked) > 50
    nxt = copy.deepcopy(worked)
    nxt.step_day()
    for j in picked[:200]:  # a bush picked yesterday has little ripe on it today
        assert nxt.plants.ripe_share[j] < 1.0 / REPICK_DAYS + 1e-6 or nxt.agents.picked_on[
            j
        ] == date(2026, 12, 8)


def test_the_days_routines(worked):
    day = date(2026, 12, 7)
    ag = worked.agents.agents
    pickers = [a for a in ag.values() if a.day.get("job") == "picking"]
    lunch = at_ms(day, 12, 50)
    assert all(
        pos_at(a, lunch)[3]
        in ("lunch", "carrying a full basket", "basket weighed at the collection point")
        for a in pickers
    )
    evening = at_ms(day, 18, 30)
    assert all(pos_at(a, evening) is None or pos_at(a, evening)[3] == "away" for a in pickers)
    cows = [a for a in ag.values() if a.kind == "cow" and not a.follow]
    assert all(pos_at(a, at_ms(day, 10))[3] in ("grazing", "to the paddock") for a in cows)
    assert all(pos_at(a, at_ms(day, 2))[3] == "in the shed" for a in cows)
    watchman = next(a for a in ag.values() if a.role == "watchman")
    assert pos_at(watchman, at_ms(day, 22))[3] == "night patrol"


def test_trackers_report_like_the_devices(worked):
    from coffwe.live.feed import LiveFeed

    feed = LiveFeed(seed=1)
    e = copy.deepcopy(worked)
    for _ in range(10):  # 00:00 .. 10:00 of the next day, with trackers listening
        e.step_hour()
        feed.add_tracks(e)
    pings = [m for _, _, m in feed.queue if m.get("type") == "track"]
    badges = [p for p in pings if p["device"].startswith("BADGE")]
    assert badges and all(p["zone"] and p["x"] is None for p in badges)
    assert all(p["measured_at"].minute % 5 == 0 for p in badges)
    collars = [p for p in pings if p["device"].startswith("COLLAR")]
    assert collars and all(p["measured_at"].minute % 15 == 0 for p in collars)
    assert all(p["delivered_at"] > p["measured_at"] for p in pings)
    from coffwe.feed.schema import TrackPing

    for p in pings:  # every one must make a valid wire message (as MqttOut builds it)
        TrackPing(
            device=p["device"],
            entity=p["entity"],
            measured_at=p["measured_at"],
            sent_at=p["delivered_at"],
            zone=p["zone"],
            x=p["x"],
            y=p["y"],
            battery_v=p["battery_v"],
        )
    assert any(p["device"].startswith("GPS") for p in pings)


def test_ingestion_stores_tracker_pings():
    from coffwe.feed.ingest import Ingestor
    from coffwe.feed.schema import TrackPing

    ing = Ingestor.__new__(Ingestor)  # just the message handling, no connections
    from coffwe.feed.ingest import Batch

    ing._batch, ing.stats, ing.clock = Batch(), {"messages": 0, "rejected": 0}, None
    t = datetime(2026, 12, 7, 9, 0, tzinfo=IST_ZONE)
    ping = TrackPing(device="BADGE-W020", entity="worker:W020", measured_at=t, zone="B3")
    ing.handle("coffwe/v1/B3/GW-B3/track", ping.model_dump_json().encode())
    gps = TrackPing(
        device="GPS-PICKUP-01",
        entity="vehicle:PICKUP-01",
        measured_at=t,
        x=10.0,
        y=-4.0,
        battery_v=12.6,
    )  # (vehicle units run off the 12 V supply)
    ing.handle("coffwe/v1/CORE/GPS-PICKUP-01/track", gps.model_dump_json().encode())
    ing.handle("coffwe/v1/B3/GW-B3/track", b'{"device": "x"}')
    assert [r[1] for r in ing._batch.tracks] == ["BADGE-W020", "GPS-PICKUP-01"]
    assert ing.stats["rejected"] == 1


def test_elephants_come_and_go_with_the_visit(estate_before):
    e = copy.deepcopy(estate_before)
    e.agents = AgentWorld(e)
    import pandas as pd

    start = pd.Timestamp(
        datetime.combine(e.day, datetime.min.time(), tzinfo=IST_ZONE)
    ) + pd.Timedelta(hours=1)
    e.wildlife.visits.append(
        {"start": start, "hours": 2, "herd_size": 3, "stations": "CORR-02,CORR-03"}
    )
    for _ in range(4):
        e.step_hour()
    herd = [a for a in e.agents.agents.values() if a.kind == "elephant"]
    assert len(herd) == 3
    during = at_ms(e.day, 2)
    assert all(pos_at(a, during) and pos_at(a, during)[3] != "away" for a in herd)
    assert all(not a.visible for a in herd)  # it's 04:00: they've gone back to the forest
    boundary = W.estate_boundary()
    xs = np.array([pos_at(a, during)[1] for a in herd])
    ys = np.array([pos_at(a, during)[2] for a in herd])
    assert not W.point_in_polygon(xs, ys, boundary).any()  # outside the fence


def test_twin_known_positions(db_run):
    import psycopg

    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.tracking import known_positions, zone_shapes
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    t = datetime(2026, 12, 7, 9, 0, tzinfo=IST_ZONE)
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM tracker_pings")
        c.execute(
            "INSERT INTO tracker_pings VALUES"
            " (%s,'BADGE-W020','worker:W020',%s,'B3',NULL,NULL,3.0),"
            " (%s,'GPS-TILLER-01','vehicle:TILLER-01',%s,NULL,10.5,-4.0,12.6),"
            " (%s,'BADGE-W021','worker:W021',%s,'B5',NULL,NULL,3.0)",
            (
                t,
                t + timedelta(seconds=3),
                t,
                t + timedelta(seconds=2),
                t + timedelta(minutes=5),
                t + timedelta(hours=1),
            ),
        )
    known = {k["key"]: k for k in known_positions(url, t + timedelta(minutes=10))}
    assert set(known) == {"worker:W020", "vehicle:TILLER-01"}  # W021's ping hadn't arrived
    zx, zy, r = zone_shapes()["B3"]
    assert known["worker:W020"]["x"] == zx and known["worker:W020"]["radius_m"] == r
    assert known["vehicle:TILLER-01"]["x"] == 10.5
    assert known_positions(url, t + timedelta(hours=3)) == [] or all(
        k["key"] == "worker:W021" for k in known_positions(url, t + timedelta(hours=3))
    )
