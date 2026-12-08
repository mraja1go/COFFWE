"""Phase 4 M1: the virtual world and entity placement, the twin service (as-of by
arrival, model fingerprint), and the twin API / web app."""

import socket
import threading
import time
from datetime import UTC, date, datetime, timedelta

import httpx
import numpy as np
import psycopg
import pytest
import uvicorn
from fastapi.testclient import TestClient

from coffwe.estate_data import BLOCKS, STATIONS, plant_specs
from coffwe.feed.ingest import UPSERT_CLOCK, psycopg_url
from coffwe.twin import service as svc_mod
from coffwe.twin import world as W
from coffwe.twin.api import create_app
from coffwe.twin.placement import PILOT_BLOCKS, place_all
from coffwe.twin.service import TwinService, model_fingerprint
from coffwe.twin.worldstore import build_world, world_payload

# --- the virtual world -------------------------------------------------------------


def test_every_block_has_an_organic_outline_at_its_true_acreage():
    shapes = W.shapes()
    by_code: dict[str, float] = {}
    for cell, poly in shapes.items():
        acres = W.polygon_area(poly) / W.ACRE_M2
        assert acres == pytest.approx(W.TARGET_ACRES[cell], rel=0.003)
        if cell != "CORE":
            code = "B10" if cell.startswith("B10") else cell
            by_code[code] = by_code.get(code, 0) + acres
        # organic, not a rectangle: the outline's edges point in many directions
        d = np.diff(poly, axis=0)
        headings = np.round(np.degrees(np.arctan2(d[:, 1], d[:, 0])) / 5)
        assert len(set(headings)) > 12, cell
    for b in BLOCKS:
        assert by_code[b.code] == pytest.approx(float(b.area_acres), rel=0.003)
    assert sum(by_code.values()) == pytest.approx(70.0, rel=0.003)


def test_blocks_do_not_overlap_and_sit_inside_the_estate_boundary():
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-450, 450, 30000), rng.uniform(-350, 350, 30000)
    shapes = W.shapes()
    hits = sum(W.point_in_polygon(xs, ys, p).astype(int) for p in shapes.values())
    assert hits.max() == 1
    boundary = W.estate_boundary()
    for poly in shapes.values():
        assert W.point_in_polygon(poly[:, 0], poly[:, 1], boundary).all()


def test_terrain_climbs_from_the_entrance_to_the_ridge():
    def mean_z(cell):
        p = W.shapes()[cell]
        return W.elevation(p[:, 0], p[:, 1]).mean()

    assert mean_z("B1") < mean_z("B4") < mean_z("CORE") < mean_z("B8") < mean_z("B10a")
    assert 1190 < mean_z("B1") < 1230 and 1270 < mean_z("B10a") < 1310


@pytest.fixture(scope="module")
def placed():
    return place_all(date(2026, 12, 1))


def test_every_pilot_plant_is_placed_once_with_its_real_tag(placed):
    tags = [e.code for e in placed if e.kind == "plant"]
    assert len(tags) == len(set(tags))
    assert set(tags) == {tag for b, _, _, tag in plant_specs() if b in PILOT_BLOCKS}
    assert len({e.key for e in placed}) == len(placed)


def test_plants_stand_inside_their_block(placed):
    shapes = W.shapes()
    for block in PILOT_BLOCKS:
        polys = [shapes["B10a"], shapes["B10b"]] if block == "B10" else [shapes[block]]
        pts = np.array([(e.x, e.y) for e in placed if e.kind == "plant" and e.area == block])
        inside = np.zeros(len(pts), dtype=bool)
        for poly in polys:
            inside |= W.point_in_polygon(pts[:, 0], pts[:, 1], poly)
        assert inside.all(), block


def test_coffee_grows_in_rows_and_every_pepper_vine_has_a_support(placed):
    by_key = {e.key: e for e in placed}
    coffee = [e for e in placed if e.attrs.get("category") == "coffee" and e.area == "B3"]
    rows = {e.attrs["row"] for e in coffee}
    assert 20 < len(rows) < 120
    for e in placed:
        if e.attrs.get("species") == "PP":
            s = by_key[e.attrs["support"]]
            assert s.area == e.area and s.attrs["species"] != "PP"
            assert np.hypot(s.x - e.x, s.y - e.y) < 1.0  # climbing it


def test_everything_else_is_placed_too(placed):
    kinds = {}
    for e in placed:
        kinds.setdefault(e.kind, set()).add(e.code)
    assert {s.code for s in STATIONS} == kinds["station"]
    assert len(kinds["hive"]) == 24 and len(kinds["building"]) == 10
    assert len(kinds["animal"]) >= 10 and len(kinds["asset"]) > 20
    assert any(e.kind == "worker" and e.area in PILOT_BLOCKS for e in placed)  # pickers in season
    for e in placed:
        assert e.z == pytest.approx(
            float(W.elevation(np.array([e.x]), np.array([e.y]))[0]), abs=0.01
        )


def test_world_payload_classifies_the_terrain():
    w = world_payload()
    t = w["terrain"]
    assert len(t["z"]) == len(t["cls"]) == t["nx"] * t["ny"]
    cls = np.array(t["cls"])
    for c in (w["classes"]["outside"], w["classes"]["estate_ground"], w["classes"]["reservoir"]):
        assert (cls == c).any()
    assert set(range(len(w["blocks"]))) <= set(cls.tolist())


# --- the twin service --------------------------------------------------------------


@pytest.fixture(scope="module")
def url(db_run):
    """coffwe_test, with three days of synthetic readings for every sensor up to
    10 Jan 2027 09:20 UTC (other modules leave only small late-November windows)."""
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    end = datetime(2027, 1, 10, 9, 15, tzinfo=UTC)
    times = [end - timedelta(minutes=15 * i) for i in range(3 * 96)]
    with psycopg.connect(url) as c:
        sensors = c.execute(
            "SELECT id, coalesce(valid_min, 0), coalesce(valid_max, 1) FROM sensors"
        ).fetchall()
        cols = [[], [], [], []]
        for sid, lo, hi in sensors:
            mid = float(lo) + 0.4 * (float(hi) - float(lo))
            for i, t in enumerate(times):
                cols[0].append(sid)
                cols[1].append(t)
                cols[2].append(t + timedelta(seconds=2))
                cols[3].append(mid + 0.01 * (i % 7))
        c.execute(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value)"
            " SELECT * FROM unnest(%s::int[], %s::timestamptz[], %s::timestamptz[],"
            " %s::float8[]) ON CONFLICT DO NOTHING",
            cols,
        )
    return url


def set_clock(url, t):
    with psycopg.connect(url) as c:
        c.execute(UPSERT_CLOCK, (t, datetime.now(UTC).timestamp(), 1.0, False))


def test_a_reading_not_yet_received_is_invisible(url):
    t = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    with psycopg.connect(url) as c:
        sid = c.execute("SELECT id FROM sensors WHERE code = 'FS-B7-soil_moisture'").fetchone()[0]
        c.execute(
            "DELETE FROM sensor_readings WHERE sensor_id = %s AND measured_at > %s",
            (sid, t - timedelta(days=5)),
        )
        c.execute(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value)"
            " VALUES (%s, %s, %s, 0.31), (%s, %s, %s, 0.99)",
            (
                sid,
                t - timedelta(hours=1),
                t - timedelta(hours=1),
                sid,
                t - timedelta(minutes=30),
                t + timedelta(hours=2),
            ),
        )  # late burst
    snap = TwinService(url).snapshot(t)
    s = snap["sensors"]["FS-B7-soil_moisture"]
    assert s["value"] == pytest.approx(0.31) and s["age_minutes"] == 60
    later = TwinService(url).snapshot(t + timedelta(hours=3))
    assert later["sensors"]["FS-B7-soil_moisture"]["value"] == pytest.approx(0.99)


def test_staleness_is_judged_against_estate_time(url):
    t = datetime(2027, 6, 1, 12, 0, tzinfo=UTC)
    snap = TwinService(url).snapshot(t + timedelta(hours=1))
    s = snap["sensors"]["FS-B7-soil_moisture"]
    assert s["stale"] is True  # newest arrived reading is 90 min old by then


def test_model_change_triggers_a_resync(url, monkeypatch):
    s = TwinService(url)
    first = s.start()
    with psycopg.connect(url) as c:
        c.execute(
            "INSERT INTO twin_state (time, entity, attribute, value, source)"
            " VALUES (now(), 'block:B1', 'probe', 1, 'observed') ON CONFLICT DO NOTHING"
        )
    assert TwinService(url).start()["resynced"] is False  # same physics: keep history
    monkeypatch.setattr(svc_mod, "model_fingerprint", lambda: "changed-physics")
    again = TwinService(url).start()
    assert again["resynced"] is True and first["fingerprint"] == model_fingerprint()
    with psycopg.connect(url) as c:
        # it clears its *own* beliefs (the estimators' rows belong to their own service)
        assert (
            c.execute("SELECT count(*) FROM twin_state WHERE source = 'observed'").fetchone()[0]
            == 0
        )


def test_tick_persists_one_belief_per_sim_hour(url):
    set_clock(url, datetime(2027, 1, 10, 9, 20, tzinfo=UTC))
    s = TwinService(url)
    s.start()
    s.tick()
    s.tick()  # same sim hour: nothing new persisted
    with psycopg.connect(url) as c:
        rows = c.execute(
            "SELECT count(DISTINCT time) FROM twin_state WHERE time = '2027-01-10 09:00+00'"
        ).fetchone()[0]
    assert rows == 1
    # same instant, whatever time zone the database session renders it in
    assert datetime.fromisoformat(s.state["as_of"]) == datetime(2027, 1, 10, 9, 20, tzinfo=UTC)


# --- API ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client(url):
    set_clock(url, datetime(2027, 1, 10, 9, 20, tzinfo=UTC))
    build_world(url, date(2027, 1, 10))
    with TestClient(create_app(url, tick_s=0.2)) as c:
        yield c


def test_api_serves_world_entities_state_and_history(client):
    w = client.get("/api/world").json()
    assert len(w["blocks"]) == 12 and w["terrain"]["nx"] > 100
    e = client.get("/api/entities").json()
    assert len(e["key"]) == len(e["x"]) > 11_000
    d = client.get("/api/entity/plant:B3-PP-00010").json()
    assert d["record"]["status"] == "active" and d["attrs"]["support"].startswith("plant:B3-")
    assert "block_conditions" in d["live"]
    st = client.get("/api/entity/station:FS-B5").json()
    assert st["live"]["station"]["health"] and "soil_moisture" in st["live"]["readings"]
    assert client.get("/api/entity/plant:NOPE").status_code == 404
    assert client.get("/api/area/B5").json()["pilot"] is True
    s = client.get("/api/state").json()
    assert set(s["blocks"]) == {b.code for b in BLOCKS} and len(s["stations"]) == 18
    assert datetime.fromisoformat(s["as_of"]) == datetime(2027, 1, 10, 9, 20, tzinfo=UTC)
    h = client.get("/api/history/WX-CORE-air_temperature?hours=24").json()
    assert h["resolution"] == "raw" and len(h["points"]) > 40
    assert all(p["t"] <= s["as_of"] for p in h["points"])  # nothing from the future
    hourly = client.get("/api/history/WX-CORE-air_temperature?hours=240").json()
    assert hourly["resolution"] == "hourly"
    assert client.get("/api/history/NOPE").status_code == 404
    assert client.get("/").status_code == 200 and "three" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_live_stream_pushes_state_events(url):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = uvicorn.Server(
        uvicorn.Config(create_app(url, tick_s=0.2), port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    got = ""
    with httpx.stream("GET", f"http://127.0.0.1:{port}/api/stream", timeout=10) as r:
        for chunk in r.iter_text():
            got += chunk
            if "event: state" in got and "\n\n" in got.split("event: state", 1)[1]:
                break
    server.should_exit = True
    thread.join(10)
    assert '"as_of"' in got and '"blocks"' in got


def test_every_building_stands_on_level_ground():
    """The ground under each building (plus a margin and its apron) is a flat terrace,
    so the hillside never cuts through a wall."""
    from coffwe.twin.placement import _core_layout

    for code, (x, y, w, d, _h, _label) in _core_layout().items():
        xs, ys = np.meshgrid(
            np.linspace(x - w / 2 - 4, x + w / 2 + 4, 25),
            np.linspace(y - d / 2 - 8, y + d / 2 + 4, 25),
        )
        z = W.elevation(xs.ravel(), ys.ravel())
        assert z.max() - z.min() < 0.01, code
        nat = W.natural_elevation(xs.ravel(), ys.ravel())
        assert nat.max() - nat.min() > 1.0, code  # it really was a slope (coop: 1.4 m)


def test_placement_is_identical_in_every_process():
    """The simulator and the twin run in different processes: they must place every plant
    identically (Python randomises str hashes per process, so nothing may depend on them)."""
    import os
    import subprocess
    import sys

    code = (
        "from coffwe.twin.placement import place_block;"
        "e=place_block('B3');print(e[100].code, round(e[100].x,4), round(e[100].y,4), len(e))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for seed in (1, 2)
    }
    assert len(outs) == 1
