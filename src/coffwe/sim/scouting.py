"""Machine scouting (Phase 4 M8): a drone and a rover that look at every coffee bush.

The estate's human scouts walk two rows a block each week (plants.py). The scouting fleet
instead looks at *every* bush, each machine with its own way of seeing:

  the drone   flies the whole estate from above each week (RGB + multispectral, ~5,000
              bushes an hour, 7 am - 5 pm). It sees the canopy: rust's yellowing and the
              leaves it has cost (defoliation), water stress, dead or missing bushes, the
              colour of the cherries. It can't see through the shade-tree canopy (the
              heavier the shade, the less it sees), nor inside a berry (no borer), and it
              doesn't fly in rain or strong wind. It finds bushes by GPS -- it can't read their
              tags -- so its detections carry a position, a little off.
  the rover   drives the gentle and moderate blocks (not the steep ones), 8 am - 4 pm, Monday to
              Saturday, ~60 bushes an hour. It goes first to the bushes the drone flagged
              (likely rust, or too shaded to judge), then sweeps the rows. Close up it reads the
              bush's tag, grades rust under the leaves, counts bored berries in a sample of 30,
              and counts ripe berries. It stays in when the ground is wet from rain.

Both run their image models on board and keep per-bush *detections* (with a confidence), not
pictures. Each detection also records the truth it was made from (`true_*`): the answer key
for grading the machines and the processing -- never sent to the twin.

The fleet only works when the standing rule "scouting by" is machines or both. Everything
here draws from its own random stream, so a run without machines is unchanged.
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np

from coffwe.estate_data import BLOCKS
from coffwe.sim.rng import stream

RUST_CLASS_EDGES = (0.02, 0.10, 0.30)  # (as the human scouts grade: 0 none ... 3 severe)
DRONE_PER_HOUR = 5000
DRONE_HOURS = range(7, 17)
DRONE_MAX_RAIN_MM_H = 0.2
DRONE_MAX_WIND_MS = 8.0
DRONE_SEES = {0: 0.0, 1: 0.30, 2: 0.75, 3: 0.93}  # chance canopy yellowing shows, by rust class
DRONE_FALSE_ALARM = 0.03  # yellowing from other causes (nutrients, sun scorch)
DRONE_GRADE_RIGHT = 0.6  # graded at the right class (else one off): canopy colour is coarse
GPS_SD_M = 0.6
ROVER_PER_HOUR = 60
ROVER_HOURS = range(8, 16)
ROVER_WET_RAIN_MM = 2.0  # rain in the last 3 hours that keeps it in the shed
ROVER_MISS = {1: 0.15, 2: 0.04, 3: 0.01}
ROVER_OFF_BY_ONE = 0.08
ROVER_FALSE_ALARM = 0.01
BERRY_SAMPLE, RIPENESS_SAMPLE = 30, 50
FAIL_PER_DAY = {"drone": 0.004, "rover": 0.006}  # on a working day
REPAIR_DAYS = (2, 6)
DEVICES = {"DRONE-01": "drone", "ROVER-01": "rover"}


def rust_class(r: np.ndarray) -> np.ndarray:
    return np.searchsorted(RUST_CLASS_EDGES, r, side="right")


def visibility(shade_pct: np.ndarray) -> np.ndarray:
    """How much of a bush the drone sees through the shade canopy (0.35 under full shade)."""
    return np.clip(1 - 0.0065 * shade_pct, 0.35, 1.0)


@dataclass
class Device:
    code: str
    kind: str
    status: str = "operational"  # operational / faulty
    back_on: date | None = None
    worked_today: bool = False
    camera: str = "ok"  # ok / dirty / miscalibrated (a Nature control, M8c)
    events: list = field(default_factory=list)


class ScoutFleet:
    def __init__(self, seed: int, plants) -> None:
        self.rng = stream(seed, "scout-fleet")
        self.devices = {c: Device(c, k) for c, k in DEVICES.items()}
        p = plants
        coffee = np.flatnonzero(p.is_coffee)
        # the drone's route: block by block, row by row, along each row (a lawnmower pattern)
        order = np.lexsort((p.x[coffee], p.row[coffee], p.block_of[coffee]))
        self.route = coffee[order]
        self.pos = 0  # next bush on this week's survey
        self.survey_started: date | None = None
        self.surveys: list[dict] = []  # each weekly survey: started, finished, bushes seen
        slope = {b.code: b.slope for b in BLOCKS}
        self.rover_ok = np.array([slope[b] != "steep" for b in p.block])  # (per plant)
        self.rover_queue: list[int] = []  # bushes the drone flagged, most suspicious first
        self.rover_sweep = 0  # next bush in the rover's own row sweep
        self.sweep_route = np.array([j for j in self.route if self.rover_ok[j]], dtype=int)
        self.detections: list[dict] = []
        self.next_id = 1
        self.rain_3h: list[float] = []

    # --- the hour ---------------------------------------------------------------------------

    def hour(self, now: datetime, wx: dict, plants, shade_pct: np.ndarray, mode: str) -> None:
        self.rain_3h = (self.rain_3h + [wx["rainfall"]])[-3:]
        if mode not in ("machines", "both"):
            return
        day, h = now.date(), now.hour
        if h == 0:
            self._new_day(day)
        if (day.weekday() == 0 and h == 0) or self.survey_started is None:
            self._new_survey(day)  # (each Monday -- and at once, the first time it's switched on)
        vis = visibility(shade_pct[plants.block_of])
        drone, rover = self.devices["DRONE-01"], self.devices["ROVER-01"]
        if (
            drone.status == "operational"
            and h in DRONE_HOURS
            and self.survey_started is not None
            and self.pos < len(self.route)
            and wx["rainfall"] <= DRONE_MAX_RAIN_MM_H
            and wx["wind_speed"] <= DRONE_MAX_WIND_MS
        ):
            batch = self.route[self.pos : self.pos + DRONE_PER_HOUR]
            self.pos += len(batch)
            drone.worked_today = True
            self._drone(now, batch, plants, vis, drone)
            if self.pos >= len(self.route):
                self.surveys[-1] |= {"finished": now.isoformat(), "seen": int(self.pos)}
        if (
            rover.status == "operational"
            and h in ROVER_HOURS
            and day.weekday() < 6
            and sum(self.rain_3h) < ROVER_WET_RAIN_MM
            and wx["rainfall"] < 0.5
        ):
            rover.worked_today = True
            self._rover(now, plants, rover)

    def _new_day(self, day: date) -> None:
        for d in self.devices.values():
            if d.status == "faulty" and d.back_on and day >= d.back_on:
                d.status, d.back_on = "operational", None
                d.events.append({"day": day, "device": d.code, "event": "repaired"})
            if (
                d.worked_today
                and d.status == "operational"
                and self.rng.random() < FAIL_PER_DAY[d.kind]
            ):
                d.status = "faulty"
                d.back_on = day + timedelta(days=int(self.rng.integers(*REPAIR_DAYS)))
                d.events.append({"day": day, "device": d.code, "event": "broke down"})
            d.worked_today = False

    def _new_survey(self, day: date) -> None:
        if self.survey_started is not None and self.pos < len(self.route):
            self.surveys[-1] |= {"finished": None, "seen": int(self.pos)}  # (weather won)
        self.survey_started, self.pos = day, 0
        self.surveys.append({"started": day.isoformat(), "finished": None, "seen": 0})

    # --- what the drone sees ------------------------------------------------------------

    def _drone(self, now: datetime, batch: np.ndarray, p, vis: np.ndarray, dev: Device) -> None:
        r = self.rng
        n = len(batch)
        v = vis[batch]
        if dev.camera == "dirty":
            v = v * 0.5
        cls = rust_class(p.rust[batch])
        alive = p.alive[batch]
        sees = r.random(n) < np.array([DRONE_SEES[c] for c in cls]) * v
        false = (cls == 0) & (r.random(n) < DRONE_FALSE_ALARM)
        graded = np.where(
            r.random(n) < DRONE_GRADE_RIGHT, cls, np.clip(cls + r.choice([-1, 1], n), 1, 3)
        )
        if dev.camera == "miscalibrated":
            graded = np.clip(graded + 1, 1, 3)
        seen_cls = np.where(sees, graded, np.where(false, 1, 0))
        dead_seen = np.where(alive, r.random(n) < 0.002, r.random(n) < 0.05 + 0.9 * v)
        minutes = np.sort(r.integers(0, 60, n))
        gx, gy = r.normal(0, GPS_SD_M, n), r.normal(0, GPS_SD_M, n)
        stress = p.water_stress[batch] + r.normal(0, 0.1, n)
        defol = p.defol[batch] + r.normal(0, 0.08, n)
        ripe = p.ripe_share[batch] + r.normal(0, 0.1, n)
        for i, j in enumerate(batch):
            conf = float(v[i] * (0.5 + 0.15 * seen_cls[i]) if seen_cls[i] else v[i] * 0.8)
            self._emit(
                now.replace(minute=int(minutes[i])),
                dev,
                j,
                p,
                {
                    "tag": None,
                    "x": round(float(p.x[j] + gx[i]), 2),
                    "y": round(float(p.y[j] + gy[i]), 2),
                    "dead": bool(dead_seen[i]),
                    "rust_class": int(seen_cls[i]) if not dead_seen[i] else None,
                    "defoliation": round(float(np.clip(defol[i], 0, 1)), 3)
                    if v[i] > 0.4 and alive[i]
                    else None,
                    "stress": round(float(np.clip(stress[i], 0, 1)), 3) if alive[i] else None,
                    "ripe_share": round(float(np.clip(ripe[i], 0, 1)), 3)
                    if alive[i] and v[i] > 0.5 and p.cherry_kg[j] > 0.05
                    else None,
                    "confidence": round(conf, 3),
                },
            )
            # flag the bush for the rover: likely rust, or too shaded to judge, or dead
            if self.rover_ok[j] and alive[i] and (seen_cls[i] >= 1 or v[i] < 0.5):
                self.rover_queue.append(int(j))
        if len(self.rover_queue) > 4000:  # (keep the most recent flags)
            self.rover_queue = self.rover_queue[-4000:]

    # --- what the rover sees ------------------------------------------------------------

    def _rover(self, now: datetime, p, dev: Device) -> None:
        r = self.rng
        todo = []
        while len(todo) < ROVER_PER_HOUR and self.rover_queue:
            todo.append(self.rover_queue.pop(0))
        while len(todo) < ROVER_PER_HOUR and len(self.sweep_route):
            todo.append(int(self.sweep_route[self.rover_sweep % len(self.sweep_route)]))
            self.rover_sweep += 1
        for k, j in enumerate(todo):
            alive = bool(p.alive[j])
            rec = {
                "tag": str(p.tag[j]),
                "x": round(float(p.x[j]), 2),
                "y": round(float(p.y[j]), 2),
                "dead": not alive,
                "rust_class": None,
                "bored_of_30": None,
                "ripe_of_50": None,
                "confidence": 0.9,
            }
            if alive:
                c = int(rust_class(np.array([p.rust[j]]))[0])
                seen = c
                if c > 0 and r.random() < ROVER_MISS[c]:
                    seen = 0
                elif c == 0 and r.random() < ROVER_FALSE_ALARM:
                    seen = 1
                elif seen > 0 and r.random() < ROVER_OFF_BY_ONE:
                    seen = int(np.clip(seen + r.choice([-1, 1]), 1, 3))
                if dev.camera == "miscalibrated":
                    seen = min(seen + 1, 3)
                rec["rust_class"] = seen
                if p.cherry_kg[j] > 0.01:
                    rec["bored_of_30"] = int(r.binomial(BERRY_SAMPLE, p.borer[j]))
                    rec["ripe_of_50"] = int(r.binomial(RIPENESS_SAMPLE, p.ripe_share[j]))
                if dev.camera == "dirty":
                    rec["confidence"] = 0.5
            self._emit(now.replace(minute=int(k * 60 / max(len(todo), 1))), dev, j, p, rec)

    # --- one detection --------------------------------------------------------------------

    def _emit(self, at: datetime, dev: Device, j: int, p, rec: dict) -> None:
        self.detections.append(
            {
                "id": self.next_id,
                "measured_at": at,
                "device": dev.code,
                "kind": dev.kind,
                **rec,
                # the answer key (never sent): what was really there
                "true_tag": str(p.tag[j]),
                "true_alive": bool(p.alive[j]),
                "true_rust": round(float(p.rust[j]), 4),
                "true_defol": round(float(p.defol[j]), 4),
                "true_borer": round(float(p.borer[j]), 4),
                "true_ripe_share": round(float(p.ripe_share[j]), 4),
            }
        )
        self.next_id += 1

    def status(self) -> dict:
        return {
            c: {"kind": d.kind, "status": d.status, "back_on": d.back_on, "camera": d.camera}
            for c, d in self.devices.items()
        } | {
            "survey": self.surveys[-1] if self.surveys else None,
            "progress": self.pos / max(len(self.route), 1),
            "rover_queue": len(self.rover_queue),
        }
