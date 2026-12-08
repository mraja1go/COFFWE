"""The virtual field hardware, live: the same devices as `devices.py`, one reading at a time.

Phase 3's devices processed a whole season per sensor in one vectorised pass. A living
estate produces truth an hour at a time, so here every device keeps its state between
readings and moves it forward one 15-minute interval at a time:

  sensor   calibration (gain, bias: drawn once at installation), drift (a bounded
           random walk), a stuck episode in progress (and the value it is stuck on),
           a clogged rain-gauge funnel, the tipping bucket's remainder, its message seq
  station  battery state of charge and brown-out, the radio link (good / bad Markov
           chain), and the store-and-forward buffer of readings waiting for the link

The behaviours and their rates are exactly devices.py's (same constants); only the
order of random draws differs, so a live feed is statistically -- not reading for
reading -- the same as a replayed one. Every reading still carries its fault label.

Faults you inject from the Nature panel (Phase 4 M5) sit on top of the natural ones, and
stay until a technician fixes them (a sensor-service order) or you cancel them:

  stuck    the sensor repeats its last reading                     label "stuck"
  drift    its reading wanders off at a steady rate per day        label "drift"
  clog     the rain gauge's funnel is blocked: rain goes unseen     label "clogged"
  battery  the station's battery fails: the charge drains ~a third a day, the voltage
           sags, then the station browns out                       fate "brownout"
  radio    the antenna is damaged: the link stays bad, readings are buffered (or lost)

Repairs: clean (unclog the gauge), recalibrate (zero the bias and drift), replace (a new
sensor: new small calibration error, no fault), battery (a fresh battery), radio (fixed).
"""

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from coffwe.estate_data import STATIONS
from coffwe.feed.devices import (
    BATTERY_CHARGE_PER_WM2,
    BATTERY_DRAIN_PER_DAY,
    BROWNOUT_BELOW,
    BUFFER_READINGS,
    DETECTOR_FALSE_ALARM,
    DETECTOR_MISS,
    DUPLICATE_RATE,
    LINK_BAD_TO_GOOD,
    LINK_GOOD_TO_BAD,
    LINK_RAIN_PENALTY,
    MODELS,
    MOTION_FALSE_PER_READING,
    MOTION_MISS,
    RAIN_CLOG_CLEARED_WEEKDAY,
    RAIN_CLOG_PER_DAY,
    READINGS_PER_DAY,
    RECOVER_ABOVE,
    STORE_AND_FORWARD,
)
from coffwe.feed.truth import REPORT_MINUTES, SensorRef, all_sensors
from coffwe.sim.rng import stream

STEP = timedelta(minutes=REPORT_MINUTES)
FAILING_BATTERY_DRAIN = 0.3  # a failing battery holds no charge: ~a third gone a day
INJECTABLE = ("stuck", "drift", "clog", "battery", "radio")
JOBS = ("clean", "recalibrate", "replace", "battery", "radio")


@dataclass
class SensorState:
    ref: SensorRef
    rng: np.random.Generator
    gain: float = 1.0
    bias: float = 0.0
    drift: float = 0.0
    stuck_left: int = 0
    stuck_value: float = 0.0
    last_value: float | None = None
    clogged: bool = False
    clog_age: int = 0
    caught: float = 0.0  # tipping bucket: water caught so far (keeps the remainder)
    tips: int = 0
    forced_stuck: bool = False  # injected faults (Nature panel)
    forced_drift_per_day: float = 0.0
    forced_drift: float = 0.0
    forced_clog: bool = False

    def read(self, x: float, t: datetime) -> tuple[float, str]:
        """One reading of true value x at time t -> (value, fault label)."""
        m, model, rng = self.ref.measurement, MODELS[self.ref.measurement], self.rng
        if m == "rainfall":
            if self.forced_clog:
                self.clogged = True  # (the Saturday round doesn't clear a blocked funnel)
            elif self.clogged:
                self.clog_age += 1
                if t.weekday() == RAIN_CLOG_CLEARED_WEEKDAY and self.clog_age > 4:
                    self.clogged = False  # the Saturday round clears the funnel
            elif rng.random() < RAIN_CLOG_PER_DAY / READINGS_PER_DAY:
                self.clogged, self.clog_age = True, 0
            fault = "clogged" if self.clogged and x > 0 else ""
            self.caught += 0.0 if self.clogged else x * self.gain
            tips = math.floor(self.caught / model.resolution)
            value, self.tips = (tips - self.tips) * model.resolution, tips
            return round(value, 4), fault
        if m == "rain_detected":
            if x == 0 and rng.random() < DETECTOR_FALSE_ALARM:
                return 1.0, "false_alarm"
            if x == 1 and rng.random() < DETECTOR_MISS:
                return 0.0, "missed"
            return float(x), ""
        if m == "motion_events":
            seen = int(rng.binomial(int(x), 1 - MOTION_MISS))
            false = int(rng.poisson(MOTION_FALSE_PER_READING))
            fault = "false_trigger" if false else "missed" if seen < x else ""
            return float(seen + false), fault

        if model.drift_sd_per_day:
            bound = 3 * model.drift_sd_per_day * np.sqrt(365)
            step = rng.normal(0, model.drift_sd_per_day * np.sqrt(1 / READINGS_PER_DAY))
            self.drift = float(np.clip(self.drift + step, -bound, bound))
        noise = rng.normal(0, 1) * (model.noise_sd + model.noise_rel * abs(x))
        value = x * self.gain + self.bias + self.drift + noise
        fault = ""
        if model.spike_per_reading and rng.random() < model.spike_per_reading:
            value += rng.choice([-1, 1]) * model.spike_size
            fault = "spike"
        if (
            self.stuck_left == 0
            and model.stuck_per_day
            and (rng.random() < model.stuck_per_day / READINGS_PER_DAY)
        ):
            hours = rng.exponential(model.stuck_hours)
            self.stuck_left = max(1, int(hours * 60 / REPORT_MINUTES))
            self.stuck_value = self.last_value if self.last_value is not None else value
        if self.forced_drift_per_day:
            self.forced_drift += self.forced_drift_per_day / READINGS_PER_DAY
            value += self.forced_drift
            fault = fault or "drift"
        if self.forced_stuck:
            if self.last_value is not None:
                self.stuck_value = self.last_value
            self.stuck_left = max(self.stuck_left, 1)
        if self.stuck_left:  # a stuck sensor repeats the last reading it took
            if not self.forced_stuck:
                self.stuck_left -= 1
            value, fault = self.stuck_value, "stuck"
        if fault != "spike":
            if (
                self.ref.valid_min is not None
                and self.ref.valid_min >= 0
                and m != "air_temperature"
            ):
                value = max(value, 0.0)
            if self.ref.unit == "%":
                value = min(max(value, 0.0), 100.0)
        if model.resolution:
            value = round(value / model.resolution) * model.resolution
        if fault != "stuck":
            self.last_value = value
        return round(value, 4), fault

    def repair(self, job: str) -> None:
        model = MODELS[self.ref.measurement]
        if job in ("clean", "replace"):
            self.forced_clog, self.clogged, self.clog_age = False, False, 0
        if job in ("recalibrate", "replace"):
            self.bias, self.drift, self.forced_drift, self.forced_drift_per_day = 0.0, 0.0, 0.0, 0.0
            if self.ref.measurement not in ("rainfall", "rain_detected", "motion_events"):
                self.gain = 1.0
        if job == "replace":  # a new sensor: a fresh (smaller) calibration error, no faults
            self.forced_stuck, self.stuck_left = False, 0
            if model.bias_sd:
                self.bias = float(self.rng.normal(0, model.bias_sd / 3))


@dataclass
class StationState:
    code: str
    station_type: str
    rng: np.random.Generator
    sensors: list[SensorState]
    soc: float = 0.8
    browned_out: bool = False
    bad: bool = False
    day: object = None
    solar_today: list[float] = field(default_factory=list)
    buffer: list[dict] = field(default_factory=list)  # readings waiting for the link
    seq: int = 0
    forced_drain: bool = False  # injected: a failing battery
    forced_radio: bool = False  # injected: a damaged antenna
    radio_fixed: bool = False  # repaired: the link comes back at the next reading

    @property
    def battery_v(self) -> float:
        return round(3.3 + 0.9 * self.soc + float(self.rng.normal(0, 0.01)), 2)


class LiveDevices:
    """All 65 sensors on 18 stations, stepped reading by reading."""

    def __init__(self, seed: int) -> None:
        kind = {s.code: s.station_type for s in STATIONS}
        by_station: dict[str, list[SensorState]] = {}
        for ref in all_sensors():
            rng = stream(seed, f"live-device-{ref.code}")
            m = MODELS[ref.measurement]
            st = SensorState(ref, rng)
            if ref.measurement == "rainfall":
                st.gain = 1 + rng.normal(0, m.gain_sd)
            elif ref.measurement not in ("rain_detected", "motion_events"):
                st.gain = 1 + rng.normal(0, m.gain_sd) if m.gain_sd else 1.0
                st.bias = rng.normal(0, m.bias_sd) if m.bias_sd else 0.0
            by_station.setdefault(ref.station_code, []).append(st)
        self.stations = [
            StationState(code, kind[code], stream(seed, f"live-link-{code}"), sensors)
            for code, sensors in sorted(by_station.items())
        ]

    def step(self, t: datetime, truth: dict[str, float], rain_mm_h: float, solar_wm2: float):
        """One reporting interval at time t. Returns (messages, labels, status changes).

        messages: what leaves the stations now or later (each with its delivered_at)
        labels:   every scheduled reading with truth, value, fault and fate
        status:   (station, "online"/"offline") when a station browns out or recovers
        """
        messages, labels, status = [], [], []
        for st in self.stations:
            # --- battery: a daily energy balance, settled at the first reading of a day
            if st.day != t.date():
                if st.day is not None:
                    sun = float(np.mean(st.solar_today)) if st.solar_today else 200.0
                    drain = BATTERY_DRAIN_PER_DAY + (
                        FAILING_BATTERY_DRAIN if st.forced_drain else 0
                    )
                    charge = 0.0 if st.forced_drain else BATTERY_CHARGE_PER_WM2 * sun
                    st.soc = float(np.clip(st.soc + charge - drain, 0, 1))
                    was = st.browned_out
                    if st.browned_out and st.soc > RECOVER_ABOVE:
                        st.browned_out = False
                    elif not st.browned_out and st.soc < BROWNOUT_BELOW:
                        st.browned_out = True
                    if was != st.browned_out:
                        status.append((st.code, "offline" if st.browned_out else "online"))
                st.day, st.solar_today = t.date(), []
            st.solar_today.append(solar_wm2)
            # --- radio link: one step of the good/bad chain
            u = st.rng.random()
            was_bad = st.bad
            if st.forced_radio:
                st.bad = True
            elif st.radio_fixed:  # (so the buffer below is flushed, as on any reconnection)
                st.bad, st.radio_fixed = False, False
            elif st.bad:
                st.bad = u >= LINK_BAD_TO_GOOD
            else:
                st.bad = u < LINK_GOOD_TO_BAD + (LINK_RAIN_PENALTY if rain_mm_h > 5 else 0)
            # the link just came back: flush what the station buffered, oldest first
            if was_bad and not st.bad and st.buffer:
                for k, msg in enumerate(st.buffer):
                    msg["delivered_at"] = t + timedelta(seconds=2 * (k + 1))
                    msg["link_status"] = "late"
                    messages.append(msg)
                st.buffer = []
            if st.browned_out:
                for s in st.sensors:
                    labels.append(self._label(s, t, truth.get(s.ref.code), None, "", "brownout"))
                continue
            battery = st.battery_v
            for s in st.sensors:
                x = truth.get(s.ref.code)
                if x is None:
                    continue
                value, fault = s.read(x, t)
                st.seq += 1
                msg = {
                    "sensor_code": s.ref.code,
                    "station_code": st.code,
                    "measurement": s.ref.measurement,
                    "unit": s.ref.unit,
                    "measured_at": t,
                    "value": value,
                    "seq": st.seq,
                    "battery_v": battery,
                }
                if not st.bad:
                    msg["delivered_at"] = t + timedelta(
                        seconds=float(st.rng.lognormal(np.log(2.0), 0.5))
                    )
                    msg["link_status"] = "ok"
                    messages.append(msg)
                    if st.rng.random() < DUPLICATE_RATE:  # a QoS-1 retransmission
                        messages.append(
                            {**msg, "delivered_at": msg["delivered_at"] + timedelta(seconds=5)}
                        )
                elif st.station_type in STORE_AND_FORWARD:
                    st.buffer.append(msg)
                    if len(st.buffer) > BUFFER_READINGS * len(st.sensors):
                        lost = st.buffer.pop(0)  # the buffer is full: the oldest is overwritten
                        labels.append(
                            self._label(
                                None, lost["measured_at"], None, lost["value"], "", "lost", lost
                            )
                        )
                else:
                    msg["link_status"] = "lost"
                labels.append(
                    self._label(s, t, x, value, fault, msg.get("link_status", "buffered"))
                )
        return messages, labels, status

    # --- faults you inject, and the technician's repairs ---------------------------------

    def _station(self, code: str) -> StationState:
        return next(st for st in self.stations if st.code == code)

    def _sensor(self, code: str) -> SensorState:
        return next(s for st in self.stations for s in st.sensors if s.ref.code == code)

    def inject(
        self,
        fault: str,
        station: str,
        sensor: str | None = None,
        rate: float = 0.0,
        on: bool = True,
    ) -> None:
        """Start (on=True) or stop an injected fault."""
        if fault == "battery":
            self._station(station).forced_drain = on
        elif fault == "radio":
            self._station(station).forced_radio = on
        else:
            s = self._sensor(sensor)
            if fault == "stuck":
                s.forced_stuck = on
                if not on:
                    s.stuck_left = 0
            elif fault == "drift":
                s.forced_drift_per_day = rate if on else 0.0
            elif fault == "clog":
                s.forced_clog = on

    def repair(self, job: str, station: str, sensor: str | None = None) -> list[tuple]:
        """A technician's job. Returns the station status change, if any."""
        st = self._station(station)
        status = []
        if job == "battery":
            st.forced_drain, st.soc = False, 1.0
            if st.browned_out:
                st.browned_out = False
                status.append((st.code, "online"))
        elif job == "radio":
            st.forced_radio, st.radio_fixed = False, st.bad
        else:
            for s in st.sensors:
                if sensor is None or s.ref.code == sensor:
                    s.repair(job)
        return status

    @staticmethod
    def _label(s, t, x, value, fault, fate, msg=None) -> dict:
        code = s.ref.code if s else msg["sensor_code"]
        return {
            "sensor_code": code,
            "measured_at": t,
            "true_value": x,
            "value": value,
            "fault": fault,
            "fate": fate,
        }
