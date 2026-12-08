"""Sensor and station diagnosis (twin side, Phase 4 M5).

The twin looks at every reading as it *arrives* (late bursts are seen when they land) and
asks four kinds of question. Each answer that says "something's wrong" becomes an alert
with its evidence and, where a technician can fix it, a suggested sensor-service order.
While an alert is open the sensor is **quarantined**: the estimators don't use it.

1. Per-sensor statistics -- each sensor on its own
   stuck   the same value too many times in a row. How many is "too many" depends on the
           sensor: a soil probe's noise (+-0.006) is much bigger than its resolution (0.001),
           so even three identical readings are suspicious; an air thermometer's readings
           repeat by chance more often, so it takes more
   spike   one reading far from the previous one (a step no weather could make in 15 min)
           and not confirmed by the next (two far-off readings that agree = a real change)

2. Model residuals -- each reading against what the twin's physics expected
   soil-probe drift     the soil filter learns each probe's calibration bias (M4). A bias
                        that *moves* by more than 0.02 m3/m3 within three days isn't a
                        calibration offset any more: the probe is drifting
   temperature / RH     each field station against the mast's reading moved to its block
   drift                (elevation lapse rate; humidity from the same vapour pressure). Its
                        usual offset is learned slowly; a recent offset far from it, for
                        hours, means the station's sensor has drifted

3. Cross-sensor consistency -- sensors that should agree
   clogged gauge   the drying yard's rain detector says it's raining for an hour or more
                   while the mast's rain gauge records nothing. (Water the soil probes saw
                   with no rain at the gauge -- M4's inferred water gains -- corroborates it.)

4. Station health -- why a station is quiet
   battery failing   the daily mean voltage falling day after day: a forecast of when the
                     station browns out, before it happens
   browned out       the station went offline with a low battery
   radio fault       silent for many hours with a healthy battery: the link (antenna) is
                     down. A short silence followed by a late burst is a normal radio outage
                     (store-and-forward did its job) -- noted, not an alert

Alerts resolve on their own when the evidence clears (a stuck sensor starts varying again,
a silent station reports), or after the technician's job is in the maintenance log and the
readings look healthy.
"""

import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from coffwe.estate_data import BLOCKS, STATIONS
from coffwe.feed.devices import MODELS, STORE_AND_FORWARD
from coffwe.sim import climate as C

# --- thresholds ------------------------------------------------------------------------
STUCK_CHANCE = 1e-6  # identical readings by chance less likely than this: stuck
STUCK_MIN, STUCK_MAX = 4, 24
SPIKE_STEP = {  # a 15-minute change no weather could make
    "air_temperature": 6.0,
    "relative_humidity": 20.0,
    "soil_moisture": 0.08,
    "soil_temperature": 4.0,
    "solar_radiation": 450.0,
    "barometric_pressure": 4.0,
}
PROBE_DRIFT_M3, PROBE_DRIFT_DAYS = 0.02, 3
PROBE_WARMUP = timedelta(days=7)  # learning a probe's calibration is not drift
CROSS_DRIFT = {"air_temperature": 1.5, "relative_humidity": 8.0}  # degC, % offset change
CROSS_FAST_H, CROSS_SLOW_D, CROSS_MIN_H = 6, 7, 6
CLOG_DETECTOR_READINGS = 4  # an hour of "raining" at the drying yard...
CLOG_WINDOW = timedelta(hours=3)  # ...in three hours, with nothing in the gauge
BATTERY_FALL_V_PER_DAY, BATTERY_LOW_V, BROWNOUT_V = 0.08, 3.85, 3.55
SILENT_ALERT = timedelta(minutes=45)  # (the twin's 'stale': three missed reports)
NETWORK_SHARE = 0.5  # more than half the stations silent at once: the network, not them
RADIO_FAULT_AFTER = timedelta(hours=12)  # (natural outages pass 6 h ~2% of the time)
HEALTHY_AFTER_REPAIR = 8  # readings that look fine after a repair before resolving

STATION = {s.code: s for s in STATIONS}


def _ranges() -> dict[str, tuple[float, float]]:
    from coffwe.feed.truth import all_sensors

    out = {}
    for s in all_sensors():
        lo = 0.0 if (s.valid_min is not None and s.valid_min >= 0) else -math.inf
        hi = 100.0 if s.unit == "%" else math.inf
        out[s.code] = (lo, hi)
    return out


SENSOR_RANGE = _ranges()
BLOCK = {b.code: b for b in BLOCKS}
MAST = "WX-CORE"


def stuck_run(measurement: str) -> int | None:
    """How many identical readings in a row it takes to call a sensor stuck."""
    m = MODELS.get(measurement)
    if m is None or not m.noise_sd or measurement in ("leaf_wetness", "wind_speed"):
        return None
    res = m.resolution or 0.001
    p_same = min(0.9, res / (m.noise_sd * 2 * math.sqrt(math.pi)))  # P(next reading equal)
    k = 1 + math.ceil(math.log(STUCK_CHANCE) / math.log(p_same))
    return int(np.clip(k, STUCK_MIN, STUCK_MAX))


@dataclass
class Reading:
    sensor: str
    station: str
    measurement: str
    measured_at: datetime
    received_at: datetime
    value: float
    battery_v: float | None = None


@dataclass
class SensorTrack:
    last: float | None = None
    run: int = 0
    recent: deque = field(default_factory=lambda: deque(maxlen=5))
    recent_at: datetime | None = None  # when the last reference value was measured
    pending_spike: tuple | None = None  # (value, at, previous): a spike or a level change?
    fast: float | None = None  # cross-check offsets (EWMA)
    slow: float | None = None
    off_hours: int = 0
    healthy_since_job: int | None = None
    bias_hist: deque = field(default_factory=lambda: deque(maxlen=24 * 10))  # (t, bias, sd)
    bias_since: datetime | None = None


@dataclass
class StationTrack:
    last_received: datetime | None = None
    last_measured: datetime | None = None
    status: str = "online"
    volts: dict = field(default_factory=dict)  # day -> [readings]
    late_in_burst: int = 0
    last_v: float | None = None  # the last battery voltage heard


@dataclass
class Alert:
    key: tuple  # (entity, kind)
    category: str
    severity: str
    title: str
    evidence: str
    raised_at: datetime
    quarantine: bool = False
    detail: dict = field(default_factory=dict)
    resolved_at: datetime | None = None
    db_id: int | None = None
    dirty: bool = True


@dataclass
class Diagnoser:
    sensors: dict = field(default_factory=dict)
    stations: dict = field(default_factory=dict)
    alerts: dict = field(default_factory=dict)  # (entity, kind) -> open Alert
    closed: list = field(default_factory=list)  # resolved, not yet written
    detector_hits: deque = field(default_factory=lambda: deque(maxlen=64))  # times
    gauge_wet: deque = field(default_factory=lambda: deque(maxlen=64))  # times with rain
    mast: dict = field(default_factory=dict)  # measured_at -> {measurement: value}
    stats: dict = field(default_factory=lambda: {"readings": 0, "spikes": 0})

    # --- the public interface --------------------------------------------------------

    def quarantined(self) -> set[str]:
        """Sensors (codes) and stations (codes) the estimators shouldn't trust now."""
        out = set()
        for (entity, _kind), a in self.alerts.items():
            if a.quarantine:
                out.add(entity.split(":", 1)[1])
        return out

    def observe(self, now: datetime, readings: list[Reading], statuses=(), jobs=()) -> None:
        """Everything that arrived since the last call, as of estate time `now`."""
        for r in sorted(readings, key=lambda r: (r.measured_at, r.sensor)):
            if r.station == MAST:
                self.mast.setdefault(r.measured_at, {})[r.measurement] = r.value
        for r in sorted(readings, key=lambda r: (r.measured_at, r.sensor)):
            self._reading(r)
        for station, state, when in statuses:
            self._status(station, state, when)
        for job in jobs:
            self._job(job, now)
        self._clog_check(now)
        self._stations(now)
        cutoff = now - timedelta(days=2)
        for t in [t for t in self.mast if t < cutoff]:
            del self.mast[t]

    def probe_biases(self, now: datetime, biases: dict[str, tuple[float, float]]) -> None:
        """The soil filter's current bias estimate per probe (block -> (mean, sd)): a
        model-based check for drift."""
        for block, (b, sd) in biases.items():
            code = f"FS-{block}-soil_moisture"
            tr = self.sensors.setdefault(code, SensorTrack())
            tr.bias_hist.append((now, b, sd))
            tr.bias_since = tr.bias_since or now
            then = [
                (v, s) for t, v, s in tr.bias_hist if t <= now - timedelta(days=PROBE_DRIFT_DAYS)
            ]
            if not then or now - tr.bias_since < PROBE_WARMUP:
                continue  # (the twin is still learning this probe's calibration)
            b0, sd0 = then[-1]
            moved = b - b0
            key = (f"sensor:{code}", "drift")
            # (no "steady again" clearing: once quarantined, the filter stops using the
            # probe, so its bias estimate freezes -- only a recalibration clears a drift)
            # a move the twin's own uncertainty back then can't explain: the probe is drifting
            if abs(moved) > max(PROBE_DRIFT_M3, 3 * sd0):
                self._raise(
                    key,
                    "sensor",
                    "act",
                    f"{code}: soil probe drifting",
                    f"its reading has moved {moved:+.3f} m3/m3 against the soil-water "
                    f"model in {PROBE_DRIFT_DAYS} days (now {b:+.3f})",
                    now,
                    quarantine=True,
                    fix={"job": "recalibrate", "sensor": code},
                )

    def pending_writes(self) -> list[Alert]:
        out = [a for a in self.alerts.values() if a.dirty] + self.closed
        self.closed = []
        return out

    # --- alerts ----------------------------------------------------------------------

    def _raise(
        self, key, category, severity, title, evidence, now, quarantine=False, fix=None, **detail
    ) -> None:
        a = self.alerts.get(key)
        if fix:
            entity = key[0].split(":", 1)[1]
            station = fix.get("station") or (
                entity.split("-")[0] + "-" + entity.split("-")[1]
                if category == "sensor"
                else entity
            )
            detail["order"] = {
                "action": "sensor_service",
                "station": station,
                "job": fix["job"],
            } | ({"sensor": fix["sensor"]} if fix.get("sensor") else {})
        if a is None:
            self.alerts[key] = Alert(
                key, category, severity, title, evidence, now, quarantine, detail
            )
        elif (a.evidence, a.severity) != (evidence, severity):
            a.evidence, a.severity, a.detail, a.dirty = evidence, severity, a.detail | detail, True

    def _resolve(self, key, now, why: str) -> None:
        a = self.alerts.pop(key, None)
        if a is not None:
            a.resolved_at, a.dirty = now, True
            a.detail = a.detail | {"resolved": why}
            self.closed.append(a)

    # --- 1. per-sensor statistics, 2. cross-checks -------------------------------------

    def _reading(self, r: Reading) -> None:
        self.stats["readings"] += 1
        st = self.stations.setdefault(r.station, StationTrack())
        st.status = "online"  # (readings arriving: it's alive, whatever a last-will said)
        st.last_received = max(st.last_received or r.received_at, r.received_at)
        st.last_measured = max(st.last_measured or r.measured_at, r.measured_at)
        if r.battery_v is not None:
            st.volts.setdefault(r.measured_at.date(), []).append(r.battery_v)
            st.last_v = r.battery_v
        if r.received_at - r.measured_at > SILENT_ALERT:
            st.late_in_burst += 1
        m = r.measurement
        if m == "rain_detected":
            if r.value >= 1:
                self.detector_hits.append(r.measured_at)
            return
        if m == "rainfall":
            if r.value > 0:
                self.gauge_wet.append(r.measured_at)
            return
        if m == "motion_events":
            return
        tr = self.sensors.setdefault(r.sensor, SensorTrack())
        entity = f"sensor:{r.sensor}"
        # stuck
        need = stuck_run(m)
        lo, hi = SENSOR_RANGE.get(r.sensor, (-math.inf, math.inf))
        if r.value <= lo or r.value >= hi:
            need = None  # (at a physical limit -- a dry stream, saturated air, night -- a
            #              sensor legitimately repeats itself)
        tr.run = tr.run + 1 if tr.last is not None and r.value == tr.last else 1
        tr.last = r.value
        if need and tr.run >= need:
            self._raise(
                (entity, "stuck"),
                "sensor",
                "act",
                f"{r.sensor}: sensor stuck",
                f"the same reading ({r.value:g}) {tr.run} times in a row since "
                f"{(r.measured_at - timedelta(minutes=15 * (tr.run - 1))):%d %b %H:%M}",
                r.received_at,
                quarantine=True,
                fix={"job": "replace", "sensor": r.sensor},
            )
        elif tr.run == 1 and (entity, "stuck") in self.alerts:
            self._resolve((entity, "stuck"), r.received_at, "readings vary again")
        # spike: a far-off reading is held until the next one says what it was
        if tr.recent_at is not None and r.measured_at - tr.recent_at > timedelta(hours=1):
            tr.recent.clear()  # (after a gap the old values are no reference)
            tr.pending_spike = None
        if m in SPIKE_STEP and tr.pending_spike is not None:
            value, at, ref = tr.pending_spike
            tr.pending_spike = None
            if abs(r.value - value) <= SPIKE_STEP[m]:  # it agrees: the level really changed
                tr.recent.clear()
                tr.recent.append(value)
            else:  # back to where it was: that one reading was a spike
                self.stats["spikes"] += 1
                self._raise(
                    (entity, "spike"),
                    "sensor",
                    "info",
                    f"{r.sensor}: spike",
                    f"{value:g} between {ref:g} and {r.value:g} ({at:%d %b %H:%M})",
                    r.received_at,
                    quarantine=False,
                    at=at.isoformat(),
                )
                self.alerts[(entity, "spike")].dirty = True
                self._resolve((entity, "spike"), r.received_at, "a one-off reading")
        if tr.recent and m in SPIKE_STEP:
            prev = float(tr.recent[-1])  # (the previous good reading: a median lags real ramps)
            if abs(r.value - prev) > SPIKE_STEP[m]:
                tr.pending_spike = (r.value, r.measured_at, prev)
                return  # (not a reference value until the next reading vouches for it)
        tr.recent.append(r.value)
        tr.recent_at = r.measured_at
        # temperature / humidity against the mast moved to this block
        if m in CROSS_DRIFT and r.station.startswith("FS-"):
            self._cross(r, tr, entity)
        # after a repair: enough healthy readings resolve what the job fixed
        if tr.healthy_since_job is not None:
            tr.healthy_since_job += 1
            if tr.healthy_since_job >= HEALTHY_AFTER_REPAIR:
                for kind in ("stuck", "drift"):
                    self._resolve((entity, kind), r.received_at, "repaired and healthy")
                tr.healthy_since_job = None

    def _cross(self, r: Reading, tr: SensorTrack, entity: str) -> None:
        mast = self.mast.get(r.measured_at, {})
        block = BLOCK.get(r.station.split("-", 1)[1])
        if block is None or "air_temperature" not in mast:
            return
        elev = (block.elevation_min_m + block.elevation_max_m) / 2
        t_block = mast["air_temperature"] + C.LAPSE_RATE_C_PER_M * (elev - C.REFERENCE_ELEVATION_M)
        if r.measurement == "air_temperature":
            expected = t_block
        elif "relative_humidity" in mast:  # same water vapour, the block's temperature

            def es(t):
                return 0.6108 * math.exp(17.27 * t / (t + 237.3))

            expected = min(
                100.0, mast["relative_humidity"] * es(mast["air_temperature"]) / es(t_block)
            )
        else:
            return
        off = r.value - expected
        a_fast, a_slow = 1 / (4 * CROSS_FAST_H), 1 / (96 * CROSS_SLOW_D)
        tr.fast = off if tr.fast is None else tr.fast + a_fast * (off - tr.fast)
        tr.slow = off if tr.slow is None else tr.slow + a_slow * (off - tr.slow)
        limit = CROSS_DRIFT[r.measurement]
        key = (entity, "drift")
        if abs(tr.fast - tr.slow) > limit:
            tr.off_hours += 1
            if tr.off_hours >= 4 * CROSS_MIN_H:
                self._raise(
                    key,
                    "sensor",
                    "act",
                    f"{r.sensor}: drifting",
                    f"reads {tr.fast - tr.slow:+.1f} off its usual offset from the "
                    f"weather mast for {tr.off_hours // 4} h",
                    r.received_at,
                    quarantine=True,
                    fix={"job": "recalibrate", "sensor": r.sensor},
                )
        else:
            tr.off_hours = 0
            if (
                key in self.alerts
                and tr.healthy_since_job is None
                and abs(tr.fast - tr.slow) < limit / 3
            ):
                self._resolve(key, r.received_at, "back in line with the mast")

    def _clog_check(self, now: datetime) -> None:
        key = ("sensor:WX-CORE-rainfall", "clogged")
        hits = [t for t in self.detector_hits if t > now - CLOG_WINDOW]
        wet = [t for t in self.gauge_wet if t > now - CLOG_WINDOW]
        if len(hits) >= CLOG_DETECTOR_READINGS and not wet:
            self._raise(
                key,
                "sensor",
                "act",
                "Mast rain gauge: probably clogged",
                f"the drying yard's rain detector reported rain {len(hits)} times in "
                f"3 h while the gauge recorded nothing",
                now,
                quarantine=True,
                fix={"job": "clean", "sensor": "WX-CORE-rainfall", "station": MAST},
            )
        elif key in self.alerts and wet and hits:
            self._resolve(key, now, "the gauge records rain with the detector again")

    # --- 4. station health ------------------------------------------------------------

    def _status(self, station: str, state: str, when: datetime) -> None:
        st = self.stations.setdefault(station, StationTrack())
        st.status = state

    def _stations(self, now: datetime) -> None:
        # Most stations silent at once isn't many broken radios: it's the shared link --
        # the gateway, the network, the data pipeline. One alert, not eighteen.
        heard = [st.last_received for st in self.stations.values() if st.last_received]
        quiet_now = sum(1 for t in heard if now - t > SILENT_ALERT)
        network_down = len(heard) >= 4 and quiet_now / len(heard) > NETWORK_SHARE
        key = ("network:estate", "network outage")
        if network_down:
            latest = max(heard)
            self._raise(
                key,
                "station",
                "urgent",
                "Estate network: most stations silent",
                f"{quiet_now} of {len(heard)} stations have sent nothing for 45+ min (the "
                f"last data {latest:%d %b %H:%M}): a gateway, network or data-pipeline "
                "outage, not the stations themselves",
                now,
            )
        elif key in self.alerts:
            self._resolve(key, now, "stations reporting again")
        for code, spec in STATION.items():
            st = self.stations.setdefault(code, StationTrack())
            entity = f"station:{code}"
            # the battery: daily means, falling day after day
            days = sorted(d for d in st.volts if d < now.date())
            means = [float(np.mean(st.volts[d])) for d in days[-4:]]
            if len(means) >= 3:
                fall = (means[0] - means[-1]) / (len(means) - 1)
                if fall > BATTERY_FALL_V_PER_DAY and means[-1] < BATTERY_LOW_V:
                    left = max(0.0, (means[-1] - BROWNOUT_V) / fall)
                    self._raise(
                        (entity, "battery failing"),
                        "station",
                        "act",
                        f"{code}: battery failing",
                        f"daily voltage {means[0]:.2f} -> {means[-1]:.2f} V over "
                        f"{len(means) - 1} days; brownout expected in ~{left:.0f} day(s)",
                        now,
                        fix={"job": "battery", "station": code},
                    )
            for d in [d for d in st.volts if d < now.date() - timedelta(days=6)]:
                del st.volts[d]
            # silence and its cause
            if st.last_received is None:
                continue
            quiet = now - st.last_received
            last_v = st.last_v
            if st.status == "offline" and quiet > SILENT_ALERT:  # (power, not radio)
                low = last_v is not None and last_v < BATTERY_LOW_V
                self._raise(
                    (entity, "browned out"),
                    "station",
                    "urgent",
                    f"{code}: {'browned out' if low else 'offline'}",
                    f"offline; last battery reading {last_v:.2f} V" if last_v else "offline",
                    now,
                    fix={"job": "battery", "station": code},
                )
            elif network_down:
                pass  # (explained by the network outage above)
            elif quiet > RADIO_FAULT_AFTER:
                buffers = spec.station_type in STORE_AND_FORWARD
                self._raise(
                    (entity, "radio fault"),
                    "station",
                    "act",
                    f"{code}: radio fault",
                    f"nothing heard for {quiet.total_seconds() / 3600:.0f} h while it says it's "
                    f"online (last battery {last_v or 0:.2f} V)"
                    + (
                        "; it stores readings, so they'll arrive when the link is back"
                        if buffers
                        else "; readings are being lost"
                    ),
                    now,
                    fix={"job": "radio", "station": code},
                )
            elif quiet > SILENT_ALERT:
                self._raise(
                    (entity, "silent"),
                    "station",
                    "watch",
                    f"{code}: no data",
                    f"nothing heard for {quiet.total_seconds() / 60:.0f} min -- probably "
                    "a radio outage; buffered readings usually follow",
                    now,
                )
            if quiet <= SILENT_ALERT:
                for kind in ("silent", "radio fault"):
                    if (entity, kind) in self.alerts:
                        burst = st.late_in_burst
                        self._resolve(
                            (entity, kind),
                            now,
                            f"reporting again ({burst} late readings delivered)",
                        )
                st.late_in_burst = 0
                if st.status == "online":
                    self._resolve((entity, "browned out"), now, "back online")

    def _job(self, job: dict, now: datetime) -> None:
        """A technician's visit from the maintenance log."""
        station, sensor, what = job["station"], job.get("sensor"), job["job"]
        entity = f"station:{station}"
        if what == "battery":
            for kind in ("battery failing", "browned out"):
                self._resolve((entity, kind), now, "new battery fitted")
            self.stations.setdefault(station, StationTrack()).volts.clear()
        elif what == "radio":
            self._resolve((entity, "radio fault"), now, "radio repaired")
        elif what == "clean":
            self._resolve(("sensor:WX-CORE-rainfall", "clogged"), now, "gauge cleaned")
        else:  # recalibrate / replace: confirm on the next healthy readings
            codes = [sensor] if sensor else [c for c in self.sensors if c.startswith(station + "-")]
            for code in codes:
                tr = self.sensors.setdefault(code, SensorTrack())
                tr.healthy_since_job, tr.run, tr.fast, tr.slow, tr.off_hours = 0, 0, None, None, 0
                tr.bias_hist.clear()
                tr.bias_since = None
                if what == "replace" and (f"sensor:{code}", "clogged") in self.alerts:
                    self._resolve((f"sensor:{code}", "clogged"), now, "gauge replaced")
