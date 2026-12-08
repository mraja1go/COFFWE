"""Phase 4 M5: the twin diagnoses sensor and station faults, quarantines them, suggests a
fix, and clears the alert once a technician's repair shows in the data."""

from datetime import datetime, timedelta

import psycopg
import pytest

from coffwe.sim.estate import IST_ZONE
from coffwe.twin.diagnosis import Diagnoser, Reading
from coffwe.twin.evaluate import diagnosis_trial

T0 = datetime(2026, 12, 10, 6, 0, tzinfo=IST_ZONE)


@pytest.fixture(scope="module")
def trial(db_run):
    """Six weeks of April-May truth through the live devices, six faults injected on a
    schedule and repaired six days later; only what's delivered reaches the diagnoser."""
    return diagnosis_trial(db_run.run_dir)


def test_every_injected_fault_is_caught_and_cleared_after_its_repair(trial):
    for f in trial["faults"]:
        assert f["caught"], f
        assert f["cleared_after_repair"], f
    delay = {f["fault"] + ":" + f["where"]: f["delay_h"] for f in trial["faults"]}
    assert delay["stuck:FS-B3-soil_moisture"] <= 2
    assert delay["battery:FS-B9"] <= 48  # (before it browns out: the voltage falls first)
    assert delay["radio:FS-B2"] <= 13
    assert delay["drift:FS-B5-soil_moisture"] <= 4 * 24
    assert delay["drift:FS-B7-air_temperature"] <= 4 * 24


def test_no_false_alarms_on_healthy_equipment(trial):
    assert trial["false_alarms"] == []


def feed(d: Diagnoser, sensor: str, values, start=T0, station=None, m=None):
    station = station or "-".join(sensor.split("-")[:2])
    m = m or sensor.split("-", 2)[2]
    rs = [
        Reading(
            sensor,
            station,
            m,
            start + timedelta(minutes=15 * k),
            start + timedelta(minutes=15 * k, seconds=3),
            v,
            4.1,
        )
        for k, v in enumerate(values)
    ]
    d.observe(rs[-1].received_at, rs)
    return {k for k in d.alerts} | {a.key for a in d.closed}


def test_a_real_ramp_and_a_level_change_are_not_spikes_but_a_lone_jump_is():
    rh = "FS-B4-relative_humidity"
    ramp = [55, 56, 59, 66, 77, 87, 98, 98, 97]  # humidity at dusk after a shower
    assert not any(k[1] == "spike" for k in feed(Diagnoser(), rh, ramp))
    step = [60, 61, 60, 85, 86, 85, 86]  # the level really changed (and stayed)
    assert not any(k[1] == "spike" for k in feed(Diagnoser(), rh, step))
    lone = [60, 61, 60, 95, 61, 60]
    assert (f"sensor:{rh}", "spike") in feed(Diagnoser(), rh, lone)


def test_a_sensor_at_a_physical_limit_isnt_stuck_but_a_frozen_one_is():
    assert not feed(Diagnoser(), "FS-B4-relative_humidity", [100.0] * 30)  # saturated air
    assert not feed(Diagnoser(), "STR2-01-stream_flow", [0.0] * 40, m="stream_flow")  # dry stream
    keys = feed(Diagnoser(), "FS-B4-soil_moisture", [0.231] * 8)
    assert ("sensor:FS-B4-soil_moisture", "stuck") in keys


def test_the_twin_service_raises_quarantines_and_resolves_from_postgres(
    db_run, tmp_path, monkeypatch
):
    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.runner import TwinRunner
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    probe = "FS-B5-soil_moisture"
    with psycopg.connect(url) as c:
        ids = dict(c.execute("SELECT code, id FROM sensors").fetchall())
        st = dict(c.execute("SELECT code, id FROM sensor_stations").fetchall())
        c.execute("DELETE FROM sensor_readings")
        c.execute("DELETE FROM sensor_service_log")
        rows = []
        for k in range(4 * 10):  # 10 hours: B5's probe frozen for the first 6, then fine
            t = T0 + timedelta(minutes=15 * k)
            v = 0.250 if k < 24 else 0.250 + 0.004 * ((k * 7) % 5)
            rows.append((ids[probe], t, t + timedelta(seconds=4), v))
            rows.append(
                (ids["FS-B3-soil_moisture"], t, t + timedelta(seconds=4), 0.2 + 0.003 * (k % 4))
            )
            rows.append((ids["WX-CORE-rainfall"], t, t + timedelta(seconds=4), 0.0))
        c.cursor().executemany(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value, quality,"
            " late, seq, battery_v) VALUES (%s, %s, %s, %s, 'ok', false, 0, 4.1)",
            rows,
        )
        c.execute(
            "INSERT INTO sensor_service_log (serviced_at, station_id, sensor_id, job)"
            " VALUES (%s, %s, %s, 'replace')",
            (T0 + timedelta(hours=6, minutes=5), st["FS-B5"], ids[probe]),
        )
        c.execute(
            "INSERT INTO estate_clock (id, sim_time, wall_at, speed, running) VALUES (1, %s, now(),"
            " 1, false) ON CONFLICT (id) DO UPDATE SET sim_time = EXCLUDED.sim_time, wall_at ="
            " now(), speed = 1, running = false",
            (T0 + timedelta(hours=10, minutes=30),),
        )
    import coffwe.twin.runner as runner

    monkeypatch.setattr(runner, "MAX_HOURS_PER_TICK", 1)  # (an hour a tick: watch the quarantine)
    r = TwinRunner(url, checkpoint=tmp_path / "twin.pkl")
    r.start()
    quarantined_at = []
    while True:
        before = r.s.next_hour
        if not r.tick():
            break
        quarantined_at.append((before, "FS-B5-soil_moisture" in r.s.diag.quarantined()))
    assert any(q for _, q in quarantined_at)  # quarantined while frozen
    assert not quarantined_at[-1][1]  # ...and released once replaced
    with psycopg.connect(url) as c:
        alert = c.execute(
            "SELECT kind, quarantine, resolved_at, detail FROM twin_alerts WHERE entity = %s",
            (f"sensor:{probe}",),
        ).fetchone()
    kind, quarantine, resolved_at, detail = alert
    assert kind == "stuck" and quarantine
    assert detail["order"] == {
        "action": "sensor_service",
        "station": "FS-B5",
        "job": "replace",
        "sensor": probe,
    }
    assert resolved_at is not None  # replaced, and its readings vary again


def test_most_stations_silent_at_once_is_one_network_outage_not_many_radio_faults():
    from coffwe.estate_data import STATIONS

    def hour_of_readings(d, start, codes):
        rs = [
            Reading(f"{c}-air_temperature", c, "air_temperature", start, start, 20.0, 4.1)
            for c in codes
        ]
        d.observe(start + timedelta(minutes=1), rs)

    codes = [s.code for s in STATIONS]
    d = Diagnoser()
    hour_of_readings(d, T0, codes)
    d.observe(T0 + timedelta(hours=14), [])  # everything silent for 14 hours
    kinds = {k for k in d.alerts}
    assert ("network:estate", "network outage") in kinds
    assert not any(k[1] in ("radio fault", "silent") for k in kinds)
    # one station silent alone, the rest reporting: that one *is* a station problem
    d = Diagnoser()
    hour_of_readings(d, T0, codes)
    for h in range(1, 15):
        hour_of_readings(d, T0 + timedelta(hours=h), [c for c in codes if c != "FS-B4"])
    assert ("station:FS-B4", "radio fault") in d.alerts
    assert ("network:estate", "network outage") not in d.alerts
