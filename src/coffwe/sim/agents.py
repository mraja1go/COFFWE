"""The working estate: people, cattle, hens, vehicles and elephants, minute by minute.

Live estate only. Batch runs (many seasons of training data) keep the daily models; the
living estate adds this layer so you can watch the work being done -- and so the work
itself decides the harvest:

  pickers   leave the lines at 7:30, walk the roads to their block, pick bush by bush
            (each bush gives what's ripe on it; tiring as the day goes on; sheltering
            in heavy rain), carry full baskets to the block's collection point where
            each one is weighed, break for tea and lunch, and walk home at 16:30.
            The tiller-trailer hauls the sacks to the pulper. The day's harvest book --
            batches and each picker's kilos -- is built from what they actually picked.
  others    field gang (scouting rows on Mondays, spraying, weeding, fertilizer,
            mulching), processing operators, the livestock keeper (milking at 5:30 and
            16:30, cattle to and from the paddock, the Saturday hive round), the driver
            (the pickup's morning run, the tiller's haul runs), mechanic, nursery
            keeper, lab technician, manager (morning inspection walk), supervisor, and
            the night watchman's patrol.
  cattle    in the shed at night, milked, walked to the paddock to graze (heads down),
            resting at noon, back for evening milking; calves keep near their mothers.
  hens      out around the coop by day, in at night.
  vehicles  tiller + trailer, the pickup (leaves by the gate, comes back), the lorry
            on dispatch days.
  elephants on the nights the corridor model sends a herd, they walk the fence line.

Every agent's position is recorded each minute (the "truth" the 3D view animates); the
day's record for each worker -- started, hours worked, kilos, breaks, distance -- feeds
the navigator and the estate's books.
"""

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta

import numpy as np
from scipy.spatial import cKDTree

from coffwe.estate_data import BLOCKS, worker_specs
from coffwe.sim.paths import pathnet
from coffwe.sim.rng import stream

WALK = 66.0  # m per minute on roads (~1.1 m/s)
WALK_LOADED = 50.0  # with a full basket or a sprayer
COW_WALK = 30.0
TILLER = 150.0
PICKUP = 300.0
PICK_KG_PER_MIN = 0.16  # a skilled picker on a well-loaded bush
BUSH_SETUP_MIN = 0.4  # moving in, parting the branches
BASKET_KG = 14.0
REPICK_DAYS = 12  # a picked bush has little ripe cherry again for about this long
SHELTER_RAIN_MM_H = 4.0
DAY_START, DAY_END = 7 * 60 + 30, 16 * 60 + 30
BREAKS = (
    (10 * 60 + 30, 10 * 60 + 45, "tea break"),
    (12 * 60 + 30, 13 * 60 + 15, "lunch"),
    (15 * 60, 15 * 60 + 15, "tea break"),
)
TRACK_MINUTES = 6 * 60  # positions kept per agent (for the 3D view)
IST = None  # set lazily (avoid importing estate at module load)


def _ist():
    global IST
    if IST is None:
        from coffwe.sim.estate import IST_ZONE

        IST = IST_ZONE
    return IST


@dataclass
class Agent:
    key: str  # "worker:W020", "animal:C04", "vehicle:TILLER-01", "flock:HENS", "elephants:1"
    kind: str
    code: str
    x: float
    y: float
    role: str = ""
    visible: bool = True
    activity: str = "resting"
    path: list = field(default_factory=list)  # waypoints still to walk
    speed: float = WALK
    queue: list = field(default_factory=list)  # today's remaining plan: (start_min, step, params)
    busy_until: int = 0  # minute of day the current job ends
    job: dict = field(default_factory=dict)  # the job in hand (e.g. the bush being picked)
    carrying: float = 0.0
    follow: str | None = None  # calves follow their mothers
    day: dict = field(default_factory=dict)  # today's record
    track: deque = field(default_factory=lambda: deque(maxlen=TRACK_MINUTES))


class AgentWorld:
    def __init__(self, estate) -> None:
        from coffwe.twin.placement import _core_layout

        self.rng = stream(estate.seed, "agents")
        self.layout = _core_layout()
        self.today: date | None = None
        self.agents: dict[str, Agent] = {}
        self.picked_on: dict[int, date] = {}  # bush -> last day it was picked
        self.claimed: set[int] = set()
        self.collections: dict[str, list] = {}  # unit -> [(worker, kg, ripe, overripe)] today
        self.weighings: list[dict] = []  # each basket weighed today (the estate's records)
        self.records: list[dict] = []  # each worker's finished day
        self._build(estate)

    # --- the cast --------------------------------------------------------------------------

    def hubs(self) -> dict[str, tuple[float, float]]:
        h = {f"door:{k}": (v[0], v[1] - v[3] / 2 - 3) for k, v in self.layout.items()}
        cx, cy, w, d, _h, _ = self.layout["COWSHED"]
        h["paddock"] = (cx, cy - d / 2 - 22)
        h["milking"] = (cx, cy)
        net = pathnet()
        h["gate"] = net.gate_inside
        shapes = __import__("coffwe.twin.world", fromlist=["shapes"]).shapes()
        core = shapes["CORE"].mean(axis=0)
        for b in BLOCKS:
            poly = shapes["B10a" if b.code == "B10" else b.code]
            k = int(np.argmin(np.hypot(poly[:, 0] - core[0], poly[:, 1] - core[1])))
            px, py = poly[k]
            v = np.array([px - poly[:, 0].mean(), py - poly[:, 1].mean()])
            v = v / (np.linalg.norm(v) or 1)
            h[f"collect:{b.code}"] = (float(px + 5 * v[0]), float(py + 5 * v[1]))  # just outside
        return h

    def _build(self, estate) -> None:
        net = pathnet()
        self.hub = self.hubs()
        net.set_hubs(self.hub)
        home = self.hub["door:HOUSING"]
        for w in worker_specs():
            a = Agent(
                f"worker:{w.code}",
                "worker",
                w.code,
                *self._near(home, 6),
                role=w.role,
                visible=False,
                activity="at home",
            )
            self.agents[a.key] = a
        self._units = {}
        for u, idx in estate.plants.units.items():
            self._units[u] = (
                idx,
                cKDTree(np.column_stack([estate.plants.x[idx], estate.plants.y[idx]])),
            )
        cx, cy, w, d, _h, _ = self.layout["COWSHED"]
        cows = [] if estate.cattle is None else list(estate.cattle.herd.values())
        for i, c in enumerate(cows):
            self._add_cow(c, i)
        kx, ky, *_ = self.layout["COOP"]
        self.agents["flock:HENS"] = Agent(
            "flock:HENS", "flock", "HENS", kx, ky, visible=False, activity="roosting"
        )
        wx_, wy_, *_ = self.layout["WORKSHOP"]
        self.agents["vehicle:TILLER-01"] = Agent(
            "vehicle:TILLER-01",
            "vehicle",
            "TILLER-01",
            wx_ - 6,
            wy_ - 12,
            speed=TILLER,
            activity="parked",
        )
        self.agents["vehicle:PICKUP-01"] = Agent(
            "vehicle:PICKUP-01",
            "vehicle",
            "PICKUP-01",
            wx_ + 4,
            wy_ - 12,
            speed=PICKUP,
            activity="parked",
        )
        self.agents["vehicle:LORRY"] = Agent(
            "vehicle:LORRY",
            "vehicle",
            "LORRY",
            *net.gate_outside,
            speed=PICKUP,
            visible=False,
            activity="away",
        )

    def _add_cow(self, c, i: int) -> None:
        cx, cy, w, d, _h, _ = self.layout["COWSHED"]
        stall = (cx - w / 2 + 2.5 + (i % 8) * 3.0, cy - d / 4 + (i // 8) * 3.5)
        a = Agent(f"animal:{c.code}", "cow", c.code, *stall, speed=COW_WALK, activity="in the shed")
        a.job["stall"] = stall
        if c.dam_code and c.born_on.year >= 2026:
            a.follow = f"animal:{c.dam_code}"
        self.agents[a.key] = a

    def _near(self, xy, r):
        return float(xy[0] + self.rng.uniform(-r, r)), float(xy[1] + self.rng.uniform(-r, r))

    # --- each morning: the day's plan --------------------------------------------------------

    def plan_day(self, estate, day: date, crews: dict[str, list[str]], pol: dict) -> None:
        self.today = day
        self.claimed.clear()
        self.collections, self.weighings = {}, []
        for c in getattr(estate.cattle, "herd", {}).values() if estate.cattle else []:
            if f"animal:{c.code}" not in self.agents:
                self._add_cow(c, len([a for a in self.agents.values() if a.kind == "cow"]))
        crew_of = {w: unit for unit, ws in crews.items() for w in ws}
        # yesterday's spray decisions (taken after scouting) are carried out today
        sprays = [
            x
            for x in estate.manager.ipm_log
            if x["day"] == day - timedelta(days=1) and x["action"] != "gleaning"
        ]
        weeding = day.month in (12, 1) and day.weekday() in (1, 3)
        scouting = day.weekday() == 0
        fert = (
            [e for e in estate.nutrients.log if e["day"] == day]
            if getattr(estate, "nutrients", None)
            else []
        )
        day_off = pol.get("weekly_day_off", 6)
        field = [a for a in self.agents.values() if a.role == "field_worker"]
        for a in self.agents.values():
            a.queue, a.job = [], {k: v for k, v in a.job.items() if k == "stall"}
            a.day = {
                "date": day.isoformat(),
                "started": None,
                "ended": None,
                "worked_min": 0,
                "kg": 0.0,
                "baskets": 0,
                "break_min": 0,
                "distance_m": 0.0,
                "where": None,
            }
            if a.kind != "worker":
                continue
            off = day.weekday() == day_off and a.role not in ("watchman", "livestock_keeper")
            if off or self.rng.random() < 0.025:  # day off, or off sick / on leave
                a.day["absent"] = (
                    "day off" if off else ("sick" if self.rng.random() < 0.6 else "on leave")
                )
                continue
            start = DAY_START + int(self.rng.integers(-10, 12))
            if a.code in crew_of:
                self._plan(a, start, "pick", unit=crew_of[a.code])
            elif a.role == "picker":
                if 6 <= day.month <= 10:
                    self._plan(
                        a, start, "field", block=self._random_block(), job="mulching and weeding"
                    )
                else:
                    a.day["absent"] = "not needed today"
            elif a.role == "field_worker":
                k = field.index(a)
                if scouting:
                    self._plan(
                        a,
                        start,
                        "field",
                        block=BLOCKS[(k * 2 + day.toordinal()) % len(BLOCKS)].code,
                        job="scouting rows",
                    )
                elif sprays and k < len(sprays) * 2:
                    s = sprays[k % len(sprays)]
                    self._plan(
                        a,
                        start,
                        "field",
                        block=s["block_code"],
                        job=f"spraying {s['action'].split(' ')[0]}",
                        carry=True,
                    )
                elif fert and k < 4:
                    self._plan(
                        a,
                        start,
                        "field",
                        block=fert[k % len(fert)]["block_code"],
                        job=f"spreading {fert[0]['product'].lower()}",
                    )
                elif weeding:
                    self._plan(
                        a, start, "field", block=self._random_block(), job="weeding (brush cutter)"
                    )
                else:
                    self._plan(
                        a, start, "field", block=self._random_block(), job="pruning and mulching"
                    )
            elif a.role == "livestock_keeper":
                self._plan_keeper(a, day)
            elif a.role == "watchman":
                a.queue = [(18 * 60, "patrol", {})]
                a.day["started"] = "18:00"
            elif a.role == "driver":
                self._plan_driver(a, day, bool(crews), estate)
            else:
                post = {
                    "processing_operator": "PROC",
                    "mechanic": "WORKSHOP",
                    "nursery_keeper": "NURSERY",
                    "lab_technician": "LAB",
                    "manager": "LAB",
                    "supervisor": "PROC",
                }[a.role]
                if a.role == "manager":
                    self._plan(
                        a,
                        start - 30,
                        "inspect",
                        blocks=[self._random_block() for _ in range(3)],
                        post=post,
                    )
                elif a.role == "supervisor" and crews:
                    self._plan(
                        a,
                        start,
                        "supervise",
                        unit=max(crews, key=lambda u: len(crews[u])),
                        post=post,
                    )
                else:
                    self._plan(a, start - 15, "post", post=post)
        self._plan_cattle(day)
        self._plan_hens()
        self._plan_lorry(estate, day)

    def _random_block(self) -> str:
        return BLOCKS[int(self.rng.integers(0, len(BLOCKS)))].code

    def _plan(self, a: Agent, start: int, what: str, **params) -> None:
        a.queue = [(start, what, params)]

    def _plan_keeper(self, a: Agent, day: date) -> None:
        a.queue = [
            (5 * 60 + 30, "post", {"post": "COWSHED", "until": 7 * 60 + 30, "job": "milking"}),
            (
                7 * 60 + 40,
                "post",
                {"post": "COWSHED", "until": 16 * 60 + 20, "job": "cattle and bees"},
            ),
            (16 * 60 + 30, "post", {"post": "COWSHED", "until": 18 * 60, "job": "milking"}),
        ]
        if day.weekday() == 5:  # the Saturday hive round along the fence
            a.queue.insert(1, (8 * 60, "hives", {}))

    def _plan_driver(self, a: Agent, day: date, picking: bool, estate) -> None:
        a.queue = [(8 * 60 + 30, "drive", {"vehicle": "PICKUP-01", "trip": "town"})]
        if picking:
            a.queue += [
                (12 * 60 + 35, "drive", {"vehicle": "TILLER-01", "trip": "haul"}),
                (16 * 60 + 40, "drive", {"vehicle": "TILLER-01", "trip": "haul"}),
            ]

    def _plan_cattle(self, day: date) -> None:
        for a in self.agents.values():
            if a.kind == "cow":
                a.queue = [
                    (5 * 60 + 30, "cow", {"to": "milking"}),
                    (7 * 60 + 45, "cow", {"to": "paddock"}),
                    (16 * 60 + 15, "cow", {"to": "milking"}),
                    (18 * 60, "cow", {"to": "stall"}),
                ]

    def _plan_hens(self) -> None:
        a = self.agents["flock:HENS"]
        a.queue = [(6 * 60 + 30, "hens", {"out": True}), (18 * 60 + 15, "hens", {"out": False})]

    def _plan_lorry(self, estate, day: date) -> None:
        from coffwe.sim.harvest import DISPATCH_DAYS_OF_MONTH

        a = self.agents["vehicle:LORRY"]
        if day.day in DISPATCH_DAYS_OF_MONTH:
            a.queue = [(10 * 60, "lorry", {})]

    # --- every simulated hour: sixty minutes of work ------------------------------------

    def _elephants(self, estate, start: datetime) -> None:
        """A herd the corridor model sends this hour walks the outside of the fence."""
        import pandas as pd

        ts = pd.Timestamp(start)
        here = [
            v
            for v in estate.wildlife.visits
            if v["start"] <= ts < v["start"] + pd.Timedelta(hours=v["hours"])
        ]
        active = set()
        for v in here:
            vid = f"{v['start']:%Y%m%d%H}"
            stations = v["stations"].split(",")
            if not hasattr(self, "_corridor"):
                from coffwe.twin.placement import place_stations

                self._corridor = {
                    e.code: (e.x, e.y) for e in place_stations() if e.code.startswith("CORR")
                }
            x0, y0 = self._corridor[stations[0]]
            x1, y1 = self._corridor[stations[-1]]
            for k in range(v["herd_size"]):
                key = f"elephants:{vid}:{k}"
                active.add(key)
                if key not in self.agents:
                    self.agents[key] = Agent(
                        key,
                        "elephant",
                        f"{vid}-{k}",
                        x0 - 25 + 4 * k,
                        y0 - 28 - 3 * (k % 3),
                        speed=12.0,
                        activity="browsing",
                    )
                    self.agents[key].job = {
                        "what": "elephant",
                        "a": (x0, y0 - 30),
                        "b": (x1 + 30, y1 - 30),
                        "tusker": k == 0 and self.rng.random() < 0.6,
                    }
                self.agents[key].visible = True
        for key, a in list(self.agents.items()):
            if a.kind == "elephant" and key not in active:
                if a.visible:
                    a.visible, a.activity = False, "back in the forest"
                elif (
                    not a.track
                    or a.track[-1][0] < int(start.timestamp() * 1000) - TRACK_MINUTES * 60000
                ):
                    del self.agents[key]

    def _do_elephant(self, estate, a: Agent, m: int, raining: bool) -> None:
        if not a.visible:
            return
        a.activity = (
            "browsing along the fence" if self.rng.random() < 0.7 else "walking the corridor"
        )
        if not a.path and self.rng.random() < 0.15:
            (ax, ay), (bx, by) = a.job["a"], a.job["b"]
            u = self.rng.random()
            self._go(
                a,
                (
                    ax + (bx - ax) * u + self.rng.uniform(-8, 8),
                    ay + (by - ay) * u + self.rng.uniform(-10, 4),
                ),
                12.0,
                direct=True,
            )

    def run_hour(self, estate, start: datetime, wx: dict) -> None:
        raining = wx["rainfall"] >= SHELTER_RAIN_MM_H
        self._elephants(estate, start)
        m0 = start.hour * 60
        for m in range(m0, m0 + 60):
            for a in self.agents.values():
                self._minute(estate, a, m, raining)
            t = int((start + timedelta(minutes=m - m0)).timestamp() * 1000)
            for a in self.agents.values():
                d = a.day
                tally = (
                    d.get("worked_min", 0),
                    round(d.get("kg", 0.0), 2),
                    round(a.carrying, 2),
                    d.get("break_min", 0),
                    round(d.get("distance_m", 0.0)),
                )
                if a.visible:
                    a.track.append((t, round(a.x, 2), round(a.y, 2), a.activity, *tally))
                elif a.track and a.track[-1][3] != "away":
                    a.track.append((t, round(a.x, 2), round(a.y, 2), "away", *tally))

    def _go(
        self, a: Agent, to: tuple[float, float], speed: float = WALK, direct: bool = False
    ) -> None:
        a.path = [to] if direct else pathnet().route((a.x, a.y), to)[1:]
        a.speed = speed

    def _walk(self, a: Agent) -> bool:
        """Advance along the path; True while still on the way."""
        budget = a.speed
        while a.path and budget > 0:
            tx, ty = a.path[0]
            d = float(np.hypot(tx - a.x, ty - a.y))
            if d <= budget:
                a.x, a.y = tx, ty
                a.path.pop(0)
                budget -= d
                a.day["distance_m"] = a.day.get("distance_m", 0) + d
            else:
                a.x += (tx - a.x) / d * budget
                a.y += (ty - a.y) / d * budget
                a.day["distance_m"] = a.day.get("distance_m", 0) + budget
                budget = 0
        return bool(a.path)

    def _minute(self, estate, a: Agent, m: int, raining: bool) -> None:
        if a.follow and a.follow in self.agents:  # calves keep close to their mother
            mom = self.agents[a.follow]
            a.visible = mom.visible
            a.x, a.y = mom.x + 1.8, mom.y + 1.0
            a.activity = "following mother"
            return
        if a.queue and m >= a.queue[0][0]:
            _, what, params = a.queue.pop(0)
            self._start(estate, a, what, params, m)
        if a.path:
            self._walk(a)
            return
        handler = getattr(self, f"_do_{a.job.get('what', 'idle')}", None)
        if handler:
            handler(estate, a, m, raining)

    def _start(self, estate, a: Agent, what: str, params: dict, m: int) -> None:
        a.job = {**{k: v for k, v in a.job.items() if k == "stall"}, "what": what, **params}
        if a.kind == "worker":
            a.visible = True
            if a.day["started"] is None:
                a.day["started"] = f"{m // 60:02d}:{m % 60:02d}"
        a.day.setdefault(
            "job",
            {
                "pick": "picking",
                "patrol": "night patrol",
                "hives": "hive round",
                "drive": "driving",
                "supervise": "supervising the pickers",
                "inspect": "inspecting the blocks",
            }.get(what)
            or params.get("job")
            or {
                "processing_operator": "processing",
                "mechanic": "workshop",
                "nursery_keeper": "nursery",
                "lab_technician": "lab work",
                "manager": "running the estate",
            }.get(a.role, what),
        )
        if what == "pick":
            a.day["where"] = params["unit"].split("-")[0]
            self._go(a, self.hub[f"collect:{a.day['where']}"])
            a.activity = f"walking to {a.day['where']}"
        elif what == "field":
            a.day["where"] = params["block"]
            self._go(a, self.hub[f"collect:{params['block']}"])
            a.activity = f"walking to {params['block']}"
        elif what in ("post", "supervise", "inspect"):
            target = params.get("post")
            if what == "supervise":
                target = None
                a.day["where"] = params["unit"].split("-")[0]
                self._go(a, self.hub[f"collect:{a.day['where']}"])
            elif what == "inspect":
                a.job["route"] = list(params["blocks"])
            if target:
                self._go(a, self._near(self.hub[f"door:{target}"], 4))
                a.day["where"] = target
            a.activity = "walking"
        elif what == "patrol":
            a.job["loop"] = self._patrol_loop()
            a.activity = "on patrol"
        elif what == "hives":
            fence = [e for e in estate_entities_hives()]
            a.job["stops"] = fence
            a.activity = "walking to the hives"
        elif what == "drive":
            self._start_drive(estate, a, params)
        elif what == "cow":
            dest = {
                "milking": self._near(self.hub["milking"], 4),
                "paddock": self._near(self.hub["paddock"], 12),
                "stall": a.job.get("stall", self.hub["milking"]),
            }[params["to"]]
            self._go(a, dest, COW_WALK)
            a.activity = {
                "milking": "to milking",
                "paddock": "to the paddock",
                "stall": "to the shed",
            }[params["to"]]
        elif what == "hens":
            a.visible = params["out"]
            a.activity = "scratching around the coop" if params["out"] else "roosting"
        elif what == "lorry":
            a.visible = True
            self._go(a, self._near(self.hub["door:STORE"], 3), PICKUP)
            a.activity = "lorry arriving to collect the coffee"

    # --- the jobs ------------------------------------------------------------------------

    def _working(self, a: Agent, m: int) -> str | None:
        """Breaks and the end of the day; returns what the worker is doing instead, if anything."""
        for s, e, what in BREAKS:
            if s <= m < e:
                a.day["break_min"] += 1
                return what
        return None

    def _do_pick(self, estate, a: Agent, m: int, raining: bool) -> None:
        unit = a.job["unit"]
        block = unit.split("-")[0]
        if m >= DAY_END and a.job.get("phase") != "home":
            self._unload(a, block)
            a.job["phase"] = "home"
            self._go(a, self._near(self.hub["door:HOUSING"], 6))
            a.activity = "walking home"
            a.day["ended"] = f"{m // 60:02d}:{m % 60:02d}"
            return
        if a.job.get("phase") == "home":
            a.visible = False
            a.activity = "at home"
            return
        if raining:
            a.activity = "sheltering from the rain"
            return
        brk = self._working(a, m)
        if brk:
            a.activity = brk
            return
        if a.carrying >= BASKET_KG:  # basket full: to the collection point, to be weighed
            if a.job.get("phase") != "unload":
                a.job["phase"] = "unload"
                self._go(a, self._near(self.hub[f"collect:{block}"], 3), WALK_LOADED)
                a.activity = "carrying a full basket"
                return
            self._unload(a, block)
            a.job["phase"] = None
            return
        a.day["worked_min"] += 1
        bush = a.job.get("bush")
        if bush is None:
            bush = self._next_bush(estate, a, unit)
            if bush is None:  # nothing left to pick here
                a.activity = "nothing left to pick"
                return
            a.job["bush"], a.job["left"] = bush, BUSH_SETUP_MIN
            self._go(
                a,
                (float(estate.plants.x[bush]) + 0.6, float(estate.plants.y[bush])),
                WALK * 0.6,
                direct=True,
            )
            a.activity = "moving to the next bush"
            return
        a.activity = "picking"
        rate = PICK_KG_PER_MIN * estate.harvest.skill.get(a.code, 1.0)
        rate *= 1 - 0.15 * min(a.day["worked_min"] / 480, 1)  # tiring through the day
        avail = self._ripe_on(estate, bush)
        take = min(rate, avail, BASKET_KG - a.carrying)
        if take > 0:
            ripe, over = estate.coffee.pick(unit, take)
            got = ripe + over
            estate.plants.cherry_kg[bush] = max(0.0, estate.plants.cherry_kg[bush] - got)
            a.carrying += got
            a.job.setdefault("overripe", 0.0)
            a.job["overripe"] += over
        if take <= 0.01 or self._ripe_on(estate, bush) < 0.02:
            self.picked_on[bush] = self.today
            self.claimed.discard(bush)
            a.job["bush"] = None

    def _ripe_on(self, estate, j: int) -> float:
        pl = estate.plants
        if self.picked_on.get(j) == self.today:
            return 0.0
        return float(pl.cherry_kg[j] * pl.ripe_share[j])

    def _next_bush(self, estate, a: Agent, unit: str) -> int | None:
        if self._units is None:  # after a checkpoint or a copy: rebuild the bush indexes
            self.ensure(estate)
        idx, tree = self._units[unit]
        k = min(60, len(idx))
        _, near = tree.query([a.x, a.y], k=k)
        for n in np.atleast_1d(near):
            j = int(idx[n])
            if j in self.claimed or not estate.plants.alive[j]:
                continue
            last = self.picked_on.get(j)
            if last is not None and (self.today - last).days < REPICK_DAYS:
                continue
            if self._ripe_on(estate, j) >= 0.05:
                self.claimed.add(j)
                return j
        # far corners: any unclaimed bush with ripe cherry in the unit. (Vectorized: the ripe
        # test first, over the whole unit at once; then the few that pass are checked one by
        # one. The same bushes, in the same order, as the plain loop -- which, with idle
        # crews in a picked-out unit, ran once a minute per picker and was most of the
        # harness's time. A bush picked today has no ripe cherry by _ripe_on, and fails the
        # repick gap anyway.)
        pl = estate.plants
        ia = np.asarray(idx)
        cand = ia[(pl.cherry_kg[ia] * pl.ripe_share[ia]) >= 0.05]
        ripe = [
            int(j)
            for j in cand
            if j not in self.claimed
            and (
                self.picked_on.get(int(j)) is None
                or (self.today - self.picked_on[int(j)]).days >= REPICK_DAYS
            )
        ]
        if not ripe:
            return None
        d2 = (pl.x[ripe] - a.x) ** 2 + (pl.y[ripe] - a.y) ** 2
        j = ripe[int(np.argmin(d2))]  # (the first nearest, as min() takes)
        self.claimed.add(j)
        return j

    def _unload(self, a: Agent, block: str) -> None:
        if a.carrying <= 0:
            return
        unit = a.job["unit"]
        over = a.job.pop("overripe", 0.0)
        self.collections.setdefault(unit, []).append((a.code, a.carrying, over))
        self.weighings.append(
            {
                "worker": a.code,
                "unit": unit,
                "kg": round(a.carrying, 2),
                "at": a.activity,
                "minute": None,
            }
        )
        a.day["kg"] += a.carrying
        a.day["baskets"] += 1
        a.carrying = 0.0
        a.activity = "basket weighed at the collection point"

    def _do_field(self, estate, a: Agent, m: int, raining: bool) -> None:
        block = a.job["block"]
        if m >= DAY_END:
            if a.job.get("phase") != "home":
                a.job["phase"] = "home"
                self._go(a, self._near(self.hub["door:HOUSING"], 6))
                a.activity = "walking home"
                a.day["ended"] = f"{m // 60:02d}:{m % 60:02d}"
            else:
                a.visible, a.activity = False, "at home"
            return
        brk = self._working(a, m)
        if raining and "spray" not in a.job["job"]:
            a.activity = "sheltering from the rain"
            return
        if brk:
            a.activity = brk
            return
        a.day["worked_min"] += 1
        a.activity = a.job["job"]
        if not a.path and self.rng.random() < 0.08:  # move along the rows
            pl = estate.plants
            idx = np.flatnonzero((pl.block == block) & pl.alive)
            if len(idx):
                j = int(self.rng.choice(idx))
                self._go(a, (float(pl.x[j]) + 0.8, float(pl.y[j])), WALK_LOADED * 0.5, direct=True)

    def _do_post(self, estate, a: Agent, m: int, raining: bool) -> None:
        until = a.job.get("until", 17 * 60)
        if m >= until:
            if a.queue:
                return
            if a.job.get("phase") != "home":
                a.job["phase"] = "home"
                self._go(a, self._near(self.hub["door:HOUSING"], 6))
                a.activity = "walking home"
                a.day["ended"] = f"{m // 60:02d}:{m % 60:02d}"
            else:
                a.visible, a.activity = False, "at home"
            return
        brk = self._working(a, m) if a.role != "livestock_keeper" else None
        if brk:
            a.activity = brk
            return
        a.day["worked_min"] += 1
        a.activity = a.job.get("job") or {
            "processing_operator": "pulping and processing",
            "mechanic": "in the workshop",
            "nursery_keeper": "tending the nursery",
            "lab_technician": "lab work",
            "manager": "in the office",
            "supervisor": "at the processing shed",
        }.get(a.role, "at work")
        if self.rng.random() < 0.05:  # move about the workplace
            door = self.hub[f"door:{a.job['post']}"]
            self._go(a, self._near((door[0], door[1] + 6), 6), WALK * 0.5, direct=True)

    def _do_supervise(self, estate, a: Agent, m: int, raining: bool) -> None:
        if m >= DAY_END:
            a.job.update(what="post", post="PROC", until=17 * 60 + 30)
            self._go(a, self._near(self.hub["door:PROC"], 4))
            return
        a.day["worked_min"] += 1
        a.activity = "supervising the pickers"
        pickers = [
            p for p in self.agents.values() if p.job.get("unit") == a.job["unit"] and p.visible
        ]
        if pickers and self.rng.random() < 0.1:
            p = pickers[int(self.rng.integers(0, len(pickers)))]
            self._go(a, (p.x + 2, p.y + 1), WALK * 0.6, direct=True)

    def _do_inspect(self, estate, a: Agent, m: int, raining: bool) -> None:
        route = a.job.get("route", [])
        if not route or m >= 11 * 60:
            a.job.update(what="post", until=17 * 60)
            self._go(a, self._near(self.hub[f"door:{a.job['post']}"], 4))
            return
        a.day["worked_min"] += 1
        a.activity = f"inspecting {route[0]}"
        self._go(a, self.hub[f"collect:{route.pop(0)}"])

    def _do_patrol(self, estate, a: Agent, m: int, raining: bool) -> None:
        if 6 * 60 <= m < 18 * 60:
            a.visible, a.activity = False, "asleep (night shift)"
            a.day["ended"] = "06:00"
            return
        a.visible = True
        a.day["worked_min"] += 1
        a.activity = "night patrol"
        loop = a.job.setdefault("loop", self._patrol_loop())
        k = a.job.get("k", 0)
        self._go(a, loop[k % len(loop)], WALK * 0.8)
        a.job["k"] = k + 1

    def _patrol_loop(self) -> list[tuple[float, float]]:
        from coffwe.twin import world as W

        b = W.estate_boundary()
        c = b.mean(axis=0)
        pts = b[:: max(1, len(b) // 16)]
        return [
            (float(p[0] + (c[0] - p[0]) * 0.06), float(p[1] + (c[1] - p[1]) * 0.06)) for p in pts
        ]

    def _do_hives(self, estate, a: Agent, m: int, raining: bool) -> None:
        stops = a.job.get("stops") or []
        if not stops or m >= 11 * 60:
            a.job.update(what="post", post="COWSHED", until=16 * 60 + 20, job="cattle and bees")
            self._go(a, self._near(self.hub["door:COWSHED"], 4))
            return
        a.activity = "inspecting the hives"
        a.day["worked_min"] += 1
        if self.rng.random() < 0.3:
            x, y = stops.pop(0)
            self._go(a, (x, y + 1.5))

    # --- vehicles --------------------------------------------------------------------------

    def _start_drive(self, estate, a: Agent, params: dict) -> None:
        v = self.agents[f"vehicle:{params['vehicle']}"]
        a.job["vehicle"] = v.key
        a.visible = False  # in the cab
        if params["trip"] == "town":
            v.queue = []
            v.job = {"what": "trip", "legs": [("gate", None), ("away", 150), ("back", None)]}
            self._go(v, self.hub["gate"], PICKUP)
            v.activity, v.visible = "driving to town", True
        else:
            stops = [f"collect:{u.split('-')[0]}" for u in self.collections] or []
            stops = sorted(set(stops)) + ["door:PROC", "door:WORKSHOP"]
            v.job = {"what": "haul", "stops": stops, "driver": a.key}
            self._go(v, self.hub[stops[0]], TILLER)
            v.activity, v.visible = "hauling cherry sacks", True

    def _do_trip(self, estate, v: Agent, m: int, raining: bool) -> None:
        legs = v.job["legs"]
        if not legs:
            v.job, v.activity = {}, "parked"
            self._release_driver(v, m)
            return
        what, minutes = legs[0]
        if what == "gate":
            v.path = [pathnet().gate_outside]
            v.activity = "leaving by the gate"
            legs.pop(0)
        elif what == "away":
            v.visible, v.activity = False, "in town"
            v.job["away_left"] = v.job.get("away_left", minutes) - 1
            if v.job["away_left"] <= 0:
                legs.pop(0)
                v.visible = True
                v.x, v.y = pathnet().gate_outside
        elif what == "back":
            wx_, wy_, *_ = self.layout["WORKSHOP"]
            self._go(v, (wx_ + 4, wy_ - 12), PICKUP)
            v.activity = "driving back"
            legs.pop(0)

    def _do_haul(self, estate, v: Agent, m: int, raining: bool) -> None:
        stops = v.job["stops"]
        stops.pop(0)
        if not stops:
            v.job, v.activity = {}, "parked"
            self._release_driver(v, m)
            return
        self._go(v, self.hub[stops[0]], TILLER)
        v.activity = (
            "unloading at the pulper" if stops[0] == "door:PROC" else "hauling cherry sacks"
        )

    def _release_driver(self, v: Agent, m: int) -> None:
        for a in self.agents.values():
            if a.job.get("vehicle") == v.key:
                a.job = {"what": "post", "post": "WORKSHOP", "until": 17 * 60}
                a.visible = True
                a.x, a.y = v.x + 2, v.y

    def _do_lorry(self, estate, v: Agent, m: int, raining: bool) -> None:
        phase = v.job.get("phase", "loading")
        if phase == "loading":
            v.activity = "loading coffee bags"
            v.job["left"] = v.job.get("left", 60) - 1
            if v.job["left"] <= 0:
                v.job["phase"] = "leaving"
                self._go(v, pathnet().gate_outside, PICKUP)
                v.activity = "lorry leaving for the curing works"
        else:
            v.visible, v.activity, v.job = False, "away", {}

    # --- animals -------------------------------------------------------------------------------

    def _do_cow(self, estate, a: Agent, m: int, raining: bool) -> None:
        to = a.job["to"]
        if to == "milking":
            a.activity = (
                "being milked"
                if (5 * 60 + 30 <= m < 7 * 60 + 30 or 16 * 60 + 15 <= m < 18 * 60)
                else "waiting"
            )
        elif to == "paddock":
            if 12 * 60 <= m < 14 * 60 or raining:
                a.activity = "resting in the shade" if not raining else "standing in the rain"
            else:
                a.activity = "grazing"
                if self.rng.random() < 0.15:
                    px, py = self.hub["paddock"]
                    nx, ny = a.x + self.rng.uniform(-3, 3), a.y + self.rng.uniform(-3, 3)
                    if abs(nx - px) < 25 and abs(ny - py) < 14:
                        a.x, a.y = nx, ny
        else:
            a.activity = "in the shed"

    def _do_hens(self, estate, a: Agent, m: int, raining: bool) -> None:
        if a.visible and self.rng.random() < 0.2:
            kx, ky, *_ = self.layout["COOP"]
            a.x = float(np.clip(a.x + self.rng.uniform(-1.5, 1.5), kx - 8, kx + 8))
            a.y = float(np.clip(a.y + self.rng.uniform(-1.5, 1.5), ky - 12, ky - 2))

    # --- the end of the day: the harvest book and each worker's record ----------------------

    def close_day(self, estate, day: date) -> list[tuple[str, list[tuple[str, float]], float]]:
        """Each unit's picks today: (unit, [(worker, kg)], overripe kg)."""
        out = []
        for unit, picks in self.collections.items():
            per: dict[str, float] = {}
            over = 0.0
            for w, kg, o in picks:
                per[w] = per.get(w, 0.0) + kg
                over += o
            out.append((unit, [(w, round(kg, 2)) for w, kg in per.items()], over))
        for a in self.agents.values():
            if a.kind == "worker":
                rec = {
                    "worker_code": a.code,
                    "role": a.role,
                    **a.day,
                    "kg": round(a.day.get("kg", 0.0), 2),
                    "distance_m": round(a.day.get("distance_m", 0.0)),
                }
                self.records.append(rec)
        self.records = self.records[-60 * 30 :]
        return out

    def __getstate__(self):
        s = dict(self.__dict__)
        s["_units"] = None  # KD-trees: rebuilt on load
        return s

    def ensure(self, estate) -> None:
        """After loading a checkpoint: rebuild what isn't pickled (paths, KD-trees)."""
        if self._units is None:
            self._units = {
                u: (idx, cKDTree(np.column_stack([estate.plants.x[idx], estate.plants.y[idx]])))
                for u, idx in estate.plants.units.items()
            }
        net = pathnet()
        if not net.hubs:
            net.set_hubs(self.hub)


def estate_entities_hives() -> list[tuple[float, float]]:
    """Where the hives stand along the fence (from the world layout)."""
    from coffwe.twin.placement import place_core_and_livestock

    return [(e.x, e.y) for e in place_core_and_livestock() if e.kind == "hive"]


def minute_of(t: datetime) -> int:
    t = t.astimezone(_ist())
    return t.hour * 60 + t.minute


def at(day: date, minute: int) -> datetime:
    return datetime.combine(day, time(minute // 60, minute % 60), tzinfo=_ist())
