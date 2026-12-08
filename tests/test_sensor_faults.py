"""Phase 4 M5: faults injected into the live devices, labelled, and fixed by a technician."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from coffwe.feed.live_devices import STEP, LiveDevices
from coffwe.feed.truth import all_sensors
from coffwe.sim.estate import IST_ZONE

T0 = datetime(2026, 12, 10, 6, 0, tzinfo=IST_ZONE)
SOIL = "FS-B4-soil_moisture"


def truth_at(k: int, rain: float = 0.0) -> dict[str, float]:
    """A smooth, changing truth for every sensor (soil drying, a daily temperature swing)."""
    out = {}
    for s in all_sensors():
        m = s.measurement
        out[s.code] = {
            "soil_moisture": 0.30 - 0.0005 * k,
            "air_temperature": 20 + 4 * np.sin(k / 15),
            "relative_humidity": 70.0,
            "rainfall": rain,
            "rain_detected": float(rain > 0),
            "motion_events": 0.0,
            "solar_radiation": 400.0,
        }.get(m, 1.0 if m != "water_level" else 4.0)
    return out


def run(dev: LiveDevices, n: int, start: int = 0, rain: float = 0.0, solar: float = 400.0):
    readings, labels = [], []
    for k in range(start, start + n):
        msgs, lab, _status = dev.step(T0 + k * STEP, truth_at(k, rain), rain * 4, solar)
        readings += msgs
        labels += lab
    return readings, labels


def values(labels, code):
    return [(lb["value"], lb["fault"]) for lb in labels if lb["sensor_code"] == code]


@pytest.fixture
def dev():
    return LiveDevices(seed=5)


def test_a_stuck_probe_repeats_itself_until_replaced(dev):
    run(dev, 8)
    dev.inject("stuck", "FS-B4", SOIL)
    _, labels = run(dev, 40, start=8)
    got = values(labels, SOIL)
    assert len({v for v, _ in got}) == 1 and all(f == "stuck" for _, f in got)
    dev.repair("replace", "FS-B4", SOIL)
    _, labels = run(dev, 40, start=48)
    got = values(labels, SOIL)
    assert len({v for v, _ in got}) > 5 and not any(f == "stuck" for _, f in got)


def test_a_drifting_probe_wanders_off_until_recalibrated(dev):
    _, before = run(dev, 96)
    dev.inject("drift", "FS-B4", SOIL, rate=0.02)  # +0.02 m3/m3 a day
    _, during = run(dev, 96 * 3, start=96)
    err = [lb["value"] - lb["true_value"] for lb in during if lb["sensor_code"] == SOIL]
    assert err[-1] - err[0] > 0.04  # three days: ~0.06 further off
    soil = [lb["fault"] for lb in during if lb["sensor_code"] == SOIL]
    assert soil.count("drift") > 0.95 * len(soil)  # (a natural spike or stuck spell outranks it)
    dev.repair("recalibrate", "FS-B4", SOIL)
    _, after = run(dev, 96, start=96 * 4)
    err_after = np.mean(
        [lb["value"] - lb["true_value"] for lb in after if lb["sensor_code"] == SOIL]
    )
    assert abs(err_after) < 0.015  # bias and drift zeroed (noise remains)


def test_a_clogged_gauge_sees_no_rain_until_cleaned(dev):
    gauge = "WX-CORE-rainfall"
    dev.inject("clog", "WX-CORE", gauge)
    _, labels = run(dev, 24, rain=1.0)
    got = values(labels, gauge)
    assert sum(v for v, _ in got) == 0 and all(f == "clogged" for _, f in got)
    dev.repair("clean", "WX-CORE", gauge)
    _, labels = run(dev, 24, start=24, rain=1.0)
    assert sum(v for v, _ in values(labels, gauge)) > 15  # ~24 mm caught again


def test_a_failing_battery_sags_then_browns_out_until_replaced(dev):
    dev.inject("battery", "FS-B4")
    volts, browned = [], None
    for day in range(6):
        readings, labels = run(dev, 96, start=96 * day)
        b4 = [m["battery_v"] for m in readings if m["station_code"] == "FS-B4"]
        if b4:
            volts.append(np.mean(b4))
        if browned is None and any(
            lb["fate"] == "brownout" for lb in labels if lb["sensor_code"].startswith("FS-B4-")
        ):
            browned = day
    assert browned is not None and browned <= 4
    assert volts == sorted(volts, reverse=True)  # the voltage sags day by day first
    status = dev.repair("battery", "FS-B4")
    assert ("FS-B4", "online") in status
    readings, _ = run(dev, 8, start=96 * 6)
    assert any(m["station_code"] == "FS-B4" for m in readings)


def test_a_broken_radio_buffers_until_fixed_then_delivers_late(dev):
    dev.inject("radio", "FS-B4")
    readings, labels = run(dev, 16)
    assert not any(m["station_code"] == "FS-B4" for m in readings)
    assert all(
        lb["fate"] in ("buffered", "lost")
        for lb in labels
        if lb["sensor_code"].startswith("FS-B4-")
    )
    dev.repair("radio", "FS-B4")
    readings, _ = run(dev, 4, start=16)
    late = [m for m in readings if m["station_code"] == "FS-B4" and m["link_status"] == "late"]
    assert len(late) >= 5 * 16 * 0.9  # the buffered readings arrive in a burst


def test_the_live_service_applies_injected_faults_and_repairs(tmp_path):
    """Nature's sensor_fault control reaches the devices; a sensor_service order fixes it,
    lands in the maintenance log and ends the fault control."""
    from coffwe.live.feed import LiveFeed
    from coffwe.sim.controls import ControlBook

    class FakeEstate:  # just what sync_faults reads
        def __init__(self):
            self.controls, self.now, self.sensor_jobs = ControlBook(), T0, []

    e, feed = FakeEstate(), LiveFeed(seed=5)
    c = e.controls.add(
        "sensor_fault", {"fault": "stuck", "station": "FS-B4", "sensor": SOIL}, T0, None, T0
    )
    feed.sync_faults(e)
    assert feed.devices._sensor(SOIL).forced_stuck
    e.sensor_jobs.append(
        {"at": T0 + timedelta(hours=3), "station": "FS-B4", "sensor": SOIL, "job": "replace"}
    )
    e.now = T0 + timedelta(hours=3)
    feed.sync_faults(e)
    assert not feed.devices._sensor(SOIL).forced_stuck
    assert c.status == "done" and c.result["repaired"] == "replace"
