"""The living estate's sensors: each simulated hour -> readings -> MQTT, on the clock.

    estate hour H (+ H+1)  -> true value of all 65 sensors at H:00, :15, :30, :45
                              (state variables interpolated between H and H+1, so the
                              estate runs one hour ahead of the clock -- like a forecast:
                              the coming hour's physics is settled when it starts)
                           -> LiveDevices: drift, noise, faults, battery, radio, buffers
                           -> a queue ordered by delivery time
    every tick             -> publish what the clock has reached, from each station's own
                              MQTT client (as in Phase 3: per-station ids, last-will
                              "offline"); ingestion stores it in TimescaleDB as before

The fault labels (truth vs reading, fault, fate) go to data/live/labels/<day>.parquet,
one file per estate day -- Phase 6's anomaly detectors are trained and scored on them.
"""

import heapq
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from coffwe.estate_data import BLOCKS, STATIONS
from coffwe.feed.live_devices import STEP, LiveDevices
from coffwe.feed.truth import AMOUNTS, PER_HOUR, all_sensors
from coffwe.sim.rng import stream

LABELS_DIR = Path("data/live/labels")
BLOCK_INDEX = {b.code: i for i, b in enumerate(BLOCKS)}
SITE = {s.code: s.site_code for s in STATIONS}


def hour_truth(estate, back: int = 1) -> tuple[datetime, dict[str, float], dict[str, float]]:
    """The true value of every sensor's measurand in an hour the estate has simulated
    (`back` = 1: the hour it just did; 2: the one before ...)."""
    ts = estate.now - timedelta(hours=back)
    blocks, water = estate.block_hours[-back], estate.water_hours[-back]
    wx = estate.weather_hours[-back]
    passes = {r["station_code"]: r["passes"] for r in estate.wildlife_hours[-back]}
    truth = {}
    for s in all_sensors():
        st, m = s.station_code, s.measurement
        if st.startswith("FS-"):
            v = round(float(blocks[m][BLOCK_INDEX[st[3:]]]), 4)
        elif st in ("WX-CORE", "DRY-01"):
            v = float(wx["rainfall"] > 0) if m == "rain_detected" else wx[m]
        elif st == "RES-01":
            v = water["reservoir_level_m"]
        elif st == "STR2-01":
            v = water["stream2_flow_ls"]
        else:
            v = float(passes[st])
        truth[s.code] = v
    return ts, truth, {"rainfall": wx["rainfall"], "solar_radiation": wx["solar_radiation"]}


# Trackers (what the twin can know about where people, cattle and vehicles are)
BADGE_EVERY_MIN, BADGE_HEARD = 5, 0.9
GPS_SD_M, GPS_DROP = 4.0, 0.05
COLLAR_EVERY_MIN, COLLAR_SD_M, COLLAR_DROP = 15, 8.0, 0.08
GPS_VEHICLES = {"vehicle:TILLER-01", "vehicle:PICKUP-01"}


def tracker_zones() -> list[tuple[str, object]]:
    """Gateway zones, most specific first: the housing, the core, each block."""
    import numpy as np

    from coffwe.twin import world as W
    from coffwe.twin.placement import _core_layout

    hx, hy, hw, hd, _h, _ = _core_layout()["HOUSING"]
    housing = np.array(
        [
            [hx - hw / 2 - 12, hy - hd / 2 - 14],
            [hx + hw / 2 + 12, hy - hd / 2 - 14],
            [hx + hw / 2 + 12, hy + hd / 2 + 8],
            [hx - hw / 2 - 12, hy + hd / 2 + 8],
        ]
    )
    shapes = W.shapes()
    zones = [("HOUSING", housing), ("CORE", shapes["CORE"])]
    for code in ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"):
        zones.append((code, shapes[code]))
    zones += [("B10", shapes["B10a"]), ("B10", shapes["B10b"])]
    return zones


class LiveFeed:
    def __init__(self, seed: int) -> None:
        self.devices = LiveDevices(seed)
        self.split_rng = stream(seed, "live-truth-split")
        self.sensors = all_sensors()
        self.prev: tuple | None = None  # (ts, truth, mast) of the hour awaiting its successor
        self.queue: list = []  # heap of (delivered_at, n, message)
        self.counter = 0  # tie-breaker for equal delivery times (keeps the heap stable)
        self.status: list[tuple[datetime, str, str]] = []  # (when, station, online/offline)
        self.labels: list[dict] = []
        self.label_day = None
        self.stats = {"scheduled": 0, "queued": 0, "published": 0, "tracks": 0}
        self.track_rng = stream(seed, "live-trackers")

    def sync_faults(self, estate) -> None:
        """Bring the devices in line with the estate's control book: start the sensor
        faults you've injected, stop the ones you've cancelled or that have ended, and
        carry out the technicians' jobs from the maintenance log (a repair also ends the
        injected fault it fixes)."""
        book = estate.controls
        if book is None:
            return
        applied = self.__dict__.setdefault("faults_on", {})  # control id -> params
        now = estate.now
        for c in book.controls:
            if c.kind != "sensor_fault":
                continue
            active = c.active_at(now)
            if active and c.id not in applied:
                p = c.params
                self.devices.inject(p["fault"], p["station"], p.get("sensor"), p.get("rate", 0.0))
                applied[c.id] = p
            elif not active and c.id in applied:
                p = applied.pop(c.id)
                self.devices.inject(p["fault"], p["station"], p.get("sensor"), on=False)
        jobs = getattr(estate, "sensor_jobs", None) or []
        done = self.__dict__.setdefault("jobs_done", 0)
        for job in jobs[done:]:
            self.status += [
                (now, st, state)
                for st, state in self.devices.repair(job["job"], job["station"], job.get("sensor"))
            ]
            for cid, p in list(applied.items()):  # the fault this job fixes is over
                fixes = {
                    "clean": {"clog"},
                    "recalibrate": {"drift"},
                    "battery": {"battery"},
                    "radio": {"radio"},
                    "replace": {"stuck", "drift", "clog"},
                }[job["job"]]
                same = p["station"] == job["station"] and (
                    job.get("sensor") in (None, p.get("sensor"))
                )
                if same and p["fault"] in fixes:
                    applied.pop(cid)
                    c = book.get(cid)
                    if c.status == "active":
                        c.status, c.end = "done", max(now, c.start)
                        c.result = {"repaired": job["job"], "at": now.isoformat()}
                        book.unlogged.append(c)
        self.jobs_done = len(jobs)

    def add_hour(self, ts: datetime, truth: dict[str, float], mast: dict[str, float]) -> None:
        """Hour `ts` has been simulated: emit the readings of the hour before it."""
        if self.prev is not None:
            self._emit(*self.prev, nxt=truth)
        self.prev = (ts, truth, mast)

    def _emit(self, ts, truth, mast, nxt) -> None:
        split = {}
        for s in self.sensors:
            if s.measurement == "motion_events":  # whole animals, scattered over the hour
                split[s.code] = self.split_rng.multinomial(
                    int(truth[s.code]), [1 / PER_HOUR] * PER_HOUR
                )
        for q in range(PER_HOUR):
            t = ts + q * STEP
            values = {}
            for s in self.sensors:
                x0 = truth[s.code]
                if s.measurement == "rainfall":
                    values[s.code] = x0 / PER_HOUR
                elif s.measurement == "motion_events":
                    values[s.code] = float(split[s.code][q])
                elif s.measurement == "rain_detected" or s.measurement in AMOUNTS:
                    values[s.code] = x0
                else:  # state variables: straight line from this hour to the next
                    values[s.code] = x0 + (nxt[s.code] - x0) * q / PER_HOUR
            msgs, labels, status = self.devices.step(
                t, values, mast["rainfall"], mast["solar_radiation"]
            )
            for m in msgs:
                self.counter += 1
                heapq.heappush(self.queue, (m["delivered_at"], self.counter, m))
            self.status += [(t, st, state) for st, state in status]
            self._keep_labels(t, labels)
            self.stats["scheduled"] += len(labels)
            self.stats["queued"] += len(msgs)

    def _keep_labels(self, t: datetime, labels: list[dict]) -> None:
        if self.label_day is not None and t.date() != self.label_day:
            self.flush_labels()
        self.label_day = t.date()
        self.labels += labels

    def flush_labels(self) -> None:
        if not self.labels:
            return
        LABELS_DIR.mkdir(parents=True, exist_ok=True)
        frame = pd.DataFrame(self.labels)
        frame.to_parquet(LABELS_DIR / f"{self.label_day.isoformat()}.parquet", index=False)
        self.labels = []

    def add_tracks(self, estate, back: int = 0) -> None:
        """The trackers' view of the hour the estate just simulated."""
        import numpy as np

        from coffwe.twin import world as W

        world = estate.agents
        if world is None:
            return
        if getattr(self, "zones", None) is None:
            self.zones = tracker_zones()
        rng = getattr(self, "track_rng", None) or stream(0, "live-trackers")
        self.track_rng = rng
        t1 = int(estate.now.timestamp() * 1000) - back * 3600 * 1000
        t0 = t1 - 3600 * 1000
        tz = estate.now.tzinfo
        for a in world.agents.values():
            pts = [p for p in a.track if t0 <= p[0] < t1 and p[3] != "away"]
            for p in pts:
                minute = (p[0] // 60000) % 60
                when = datetime.fromtimestamp(p[0] / 1000, tz)
                msg = None
                if a.kind == "worker" and minute % BADGE_EVERY_MIN == 0:
                    zone = next(
                        (
                            z
                            for z, poly in self.zones
                            if W.point_in_polygon(np.array([p[1]]), np.array([p[2]]), poly)[0]
                        ),
                        None,
                    )
                    if zone and rng.random() < BADGE_HEARD:
                        msg = {
                            "device": f"BADGE-{a.code}",
                            "zone": zone,
                            "x": None,
                            "y": None,
                            "battery_v": round(2.9 + 0.2 * rng.random(), 2),
                        }
                elif a.key in GPS_VEHICLES and rng.random() > GPS_DROP:
                    msg = {
                        "device": f"GPS-{a.code}",
                        "zone": None,
                        "x": round(p[1] + rng.normal(0, GPS_SD_M), 1),
                        "y": round(p[2] + rng.normal(0, GPS_SD_M), 1),
                        "battery_v": 12.6,
                    }
                elif (
                    a.kind == "cow"
                    and not a.follow
                    and minute % COLLAR_EVERY_MIN == 0
                    and rng.random() > COLLAR_DROP
                ):
                    msg = {
                        "device": f"COLLAR-{a.code}",
                        "zone": None,
                        "x": round(p[1] + rng.normal(0, COLLAR_SD_M), 1),
                        "y": round(p[2] + rng.normal(0, COLLAR_SD_M), 1),
                        "battery_v": round(3.6 + 0.3 * rng.random(), 2),
                    }
                if msg is None:
                    continue
                msg |= {
                    "type": "track",
                    "entity": a.key,
                    "measured_at": when,
                    "delivered_at": when + timedelta(seconds=float(rng.uniform(1, 6))),
                }
                self.counter += 1
                heapq.heappush(self.queue, (msg["delivered_at"], self.counter, msg))
                self.stats["tracks"] = self.stats.get("tracks", 0) + 1

    def add_scout(self, estate) -> None:
        """Schedule the scouting machines' uploads for what they saw this hour (M8): the
        drone uploads at its base after landing (end of the hour, +10 min); the rover sends
        hourly over the radio, but one hour in ten it's out of range and holds them."""
        fleet = getattr(estate, "fleet", None)
        if fleet is None or not fleet.detections:
            return
        last = getattr(self, "scout_seen", 0)
        new = []
        for d in reversed(fleet.detections):  # (the newest are at the end)
            if d["id"] <= last:
                break
            new.append(d)
        if not new:
            return
        new.reverse()
        self.scout_seen = new[-1]["id"]
        rng = getattr(self, "scout_rng", None) or stream(0, "live-scout-uplink")
        self.scout_rng = rng
        by: dict = {}
        for d in new:
            by.setdefault((d["device"], d["kind"]), []).append(d)
        for (device, kind), ds in by.items():
            end = max(d["measured_at"] for d in ds).replace(minute=0, second=0) + timedelta(hours=1)
            if kind == "drone":
                at = end + timedelta(minutes=10)
            else:
                at = end + timedelta(minutes=int(rng.integers(1, 6)))
                if rng.random() < 0.1:  # out of range: sent with the next hour's
                    at += timedelta(hours=1)
            for i in range(0, len(ds), 2000):
                msg = {
                    "type": "scout",
                    "device": device,
                    "kind": kind,
                    "delivered_at": at,
                    "detections": [_scout_payload(d) for d in ds[i : i + 2000]],
                }
                self.counter += 1
                heapq.heappush(self.queue, (at, self.counter, msg))
                self.stats["scout_uploads"] = self.stats.get("scout_uploads", 0) + 1

    def due(self, now: datetime) -> list[dict]:
        """Messages whose delivery time the clock has reached, in delivery order."""
        out = []
        while self.queue and self.queue[0][0] <= now:
            out.append(heapq.heappop(self.queue)[2])
        return out

    def due_status(self, now: datetime) -> list[tuple[str, str]]:
        out = [(st, state) for t, st, state in self.status if t <= now]
        self.status = [x for x in self.status if x[0] > now]
        return out


SCOUT_FIELDS = (
    "tag",
    "x",
    "y",
    "dead",
    "rust_class",
    "defoliation",
    "stress",
    "ripe_share",
    "bored_of_30",
    "ripe_of_50",
    "confidence",
)


def _scout_payload(d: dict) -> dict:
    """What leaves the device: the detection, never its answer key (the true_* fields)."""
    return {"seq": d["id"], "measured_at": d["measured_at"]} | {k: d.get(k) for k in SCOUT_FIELDS}


class MqttOut:
    """The stations' radios: one MQTT client per station, plus the clock (admin)."""

    def __init__(self) -> None:
        from coffwe.feed import broker
        from coffwe.feed.publisher import connect, new_client
        from coffwe.feed.schema import status_topic

        cfg = broker.settings()
        user, pw = cfg.credentials("devices")
        self.clients = {}
        for st in sorted(SITE):
            c = new_client(f"live-station-{st}", user, pw)
            c.will_set(status_topic(SITE[st], st), "offline", qos=1, retain=True)
            connect(c, cfg.host, cfg.port)
            c.publish(status_topic(SITE[st], st), "online", qos=1, retain=True)
            self.clients[st] = c
        self.trackers = new_client("live-trackers", user, pw)
        connect(self.trackers, cfg.host, cfg.port)
        self.scouts = new_client("live-scouts", user, pw)  # the drone's base, the rover's radio
        connect(self.scouts, cfg.host, cfg.port)
        admin, apw = cfg.credentials("admin")
        self.admin = new_client("live-estate-clock", admin, apw)
        connect(self.admin, cfg.host, cfg.port)

    def readings(self, messages: list[dict]) -> None:
        from coffwe.feed.schema import Reading, TrackPing, reading_topic, track_topic

        for m in messages:
            if m.get("type") == "scout":  # a scouting machine's upload (M8)
                from coffwe.feed.schema import ScoutBatch, scout_topic

                batch = ScoutBatch(
                    device=m["device"],
                    kind=m["kind"],
                    sent_at=m["delivered_at"],
                    detections=m["detections"],
                )
                self.scouts.publish(
                    scout_topic("CORE", m["device"]), batch.model_dump_json(), qos=1
                )
                continue
            if m.get("type") == "track":  # a tracker ping, relayed by its gateway
                site = m["zone"] or "CORE"
                gateway = f"GW-{m['zone']}" if m["zone"] else m["device"]
                ping = TrackPing(
                    device=m["device"],
                    entity=m["entity"],
                    measured_at=m["measured_at"],
                    sent_at=m["delivered_at"],
                    zone=m["zone"],
                    x=m["x"],
                    y=m["y"],
                    battery_v=m["battery_v"],
                )
                self.trackers.publish(track_topic(site, gateway), ping.model_dump_json(), qos=1)
                continue
            r = Reading(
                sensor=m["sensor_code"],
                measured_at=m["measured_at"],
                value=m["value"],
                unit=m["unit"],
                seq=m["seq"],
                battery_v=m["battery_v"],
                sent_at=m["delivered_at"],
            )
            self.clients[m["station_code"]].publish(
                reading_topic(SITE[m["station_code"]], m["station_code"], m["measurement"]),
                r.model_dump_json(),
                qos=1,
            )

    def station_status(self, changes: list[tuple[str, str]]) -> None:
        from coffwe.feed.schema import status_topic

        for st, state in changes:
            self.clients[st].publish(status_topic(SITE[st], st), state, qos=1, retain=True)

    def clock(self, sim: datetime, wall: float, speed: float, running: bool) -> None:
        from coffwe.feed.schema import CLOCK_TOPIC, ClockState

        state = ClockState(sim_time=sim, speed=speed, running=running, wall_epoch=wall)
        self.admin.publish(CLOCK_TOPIC, state.model_dump_json(), qos=1, retain=True)

    def close(self) -> None:
        from coffwe.feed.schema import status_topic

        for st, c in self.clients.items():
            c.publish(status_topic(SITE[st], st), "offline", qos=1, retain=True).wait_for_publish(5)
            c.disconnect()
            c.loop_stop()
        self.admin.disconnect()
        self.admin.loop_stop()
        self.trackers.disconnect()
        self.trackers.loop_stop()
