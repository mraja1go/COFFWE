"""Phase 4 M3b: live sensors -- stateful devices one reading at a time, the hour -> 15-min
truth (interpolation, amounts preserved), batteries, radio dropouts and late bursts."""

from datetime import datetime, timedelta

import numpy as np
import pytest

from coffwe.feed.live_devices import STEP, LiveDevices
from coffwe.feed.truth import all_sensors
from coffwe.live.feed import LiveFeed
from coffwe.sim.estate import IST_ZONE

T0 = datetime(2026, 12, 1, tzinfo=IST_ZONE)
SENSORS = all_sensors()


def steady_truth() -> dict[str, float]:
    base = {"air_temperature": 20.0, "relative_humidity": 80.0, "rainfall": 0.5,
            "wind_speed": 2.0, "solar_radiation": 300.0, "barometric_pressure": 870.0,
            "soil_moisture": 0.25, "soil_temperature": 19.0, "leaf_wetness": 30.0,
            "rain_detected": 1.0, "water_level": 4.0, "stream_flow": 40.0,
            "motion_events": 1.0}  # fmt: skip
    return {s.code: base[s.measurement] for s in SENSORS}


@pytest.fixture(scope="module")
def run():
    """30 days of steady truth through the live devices."""
    dev = LiveDevices(seed=5)
    truth = steady_truth()
    msgs, labels = [], []
    for k in range(30 * 96):
        m, lab, _ = dev.step(T0 + k * STEP, truth, rain_mm_h=2.0, solar_wm2=300.0)
        msgs += m
        labels += lab
    return msgs, labels


def test_readings_scatter_around_the_truth_with_calibration_and_noise(run):
    msgs, _ = run
    air = [m["value"] for m in msgs if m["sensor_code"] == "WX-CORE-air_temperature"]
    assert len(air) > 2000 and abs(np.mean(air) - 20.0) < 1.0 and 0.05 < np.std(air) < 2
    pct = [m["value"] for m in msgs if m["unit"] == "%"]
    assert min(pct) >= 0 or any(m.get("fault") == "spike" for m in msgs)


def test_rain_gauge_tips_keep_the_total(run):
    """A tipping bucket reports whole 0.2 mm tips but keeps the remainder: the total is
    the truth x the gauge's calibration (minus any time its funnel was clogged)."""
    msgs, labels = run
    rain = [m for m in msgs if m["sensor_code"] == "WX-CORE-rainfall"]
    assert all(abs(m["value"] / 0.2 - round(m["value"] / 0.2)) < 1e-6 for m in rain)
    clogged = sum(
        1
        for lab in labels
        if lab["sensor_code"] == "WX-CORE-rainfall" and lab["fault"] == "clogged"
    )
    delivered = {m["measured_at"] for m in rain}
    expected = 0.5 * (len(delivered) - clogged)
    assert sum(m["value"] for m in rain) == pytest.approx(expected, rel=0.12)


def test_radio_dropouts_buffer_and_burst_or_lose(run):
    msgs, labels = run
    late = [m for m in msgs if m["link_status"] == "late"]
    assert late and all(m["delivered_at"] > m["measured_at"] + STEP for m in late)
    assert {m["station_code"] for m in late} <= {"WX-CORE", "DRY-01", "RES-01", "STR2-01"} | {
        f"FS-B{i}" for i in range(1, 11)
    }  # corridor units don't buffer...
    lost = [lab for lab in labels if lab["fate"] == "lost"]
    assert any(lab["sensor_code"].startswith("CORR-") for lab in lost)  # ...they lose
    # every station numbers its messages: no repeats except QoS-1 duplicates
    seqs = [(m["station_code"], m["seq"]) for m in msgs]
    assert len(seqs) - len(set(seqs)) < 0.01 * len(seqs)


def test_a_dull_spell_browns_a_station_out_and_sunshine_brings_it_back():
    dev = LiveDevices(seed=9)
    truth = steady_truth()
    statuses, browned = [], 0
    for k in range(25 * 96):
        sun = 40.0 if k < 12 * 96 else 600.0
        _, lab, st = dev.step(T0 + k * STEP, truth, rain_mm_h=0.0, solar_wm2=sun)
        statuses += st
        browned += sum(1 for x in lab if x["fate"] == "brownout")
    assert browned > 0
    assert ("FS-B1", "offline") in statuses and ("FS-B1", "online") in statuses


def test_feed_interpolates_states_and_splits_amounts():
    feed = LiveFeed(seed=1)
    t = T0
    a, b = steady_truth(), steady_truth()
    b["WX-CORE-air_temperature"] = 24.0
    b["WX-CORE-rainfall"] = 0.0
    a["WX-CORE-rainfall"] = 2.0
    feed.add_hour(t, a, {"rainfall": 2.0, "solar_radiation": 300})
    feed.add_hour(t + timedelta(hours=1), b, {"rainfall": 0.0, "solar_radiation": 300})
    labels = [x for x in feed.labels if x["sensor_code"] == "WX-CORE-air_temperature"]
    assert [x["true_value"] for x in labels] == [20.0, 21.0, 22.0, 23.0]  # 20 -> 24 over the hour
    rain = [x["true_value"] for x in feed.labels if x["sensor_code"] == "WX-CORE-rainfall"]
    assert sum(rain) == pytest.approx(2.0)  # the hour's 2 mm, split over 4 readings
    due = feed.due(t + timedelta(hours=2))
    assert due and all(m["delivered_at"] <= t + timedelta(hours=2) for m in due)
    assert feed.due(t - timedelta(days=1)) == []
