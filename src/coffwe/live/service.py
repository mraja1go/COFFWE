"""The living estate: the simulation running continuously on the estate clock.

    start  -> resume from the last checkpoint, or (first time / --fresh) bootstrap:
              simulate from 1 Jan 2026 up to today (~20 s), write that history into
              Postgres in bulk, then continue from the current hour in real time
    tick   -> simulate every hour the clock has passed; as each day finishes, write
              that day's records into Postgres, forget old in-memory logs, checkpoint

A checkpoint is the whole Estate pickled (numpy random streams included), plus the
clock and how far the database has been written: restart and the estate continues
exactly where it stopped -- by default it does *not* jump to today (it was "asleep");
`catch_up` fast-forwards it to the real date instead.
"""

import json
import os
import pickle
import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from coffwe.feed.ingest import psycopg_url
from coffwe.live.clock import LiveClock
from coffwe.live.feed import LiveFeed, MqttOut, hour_truth
from coffwe.sim.agents import AgentWorld
from coffwe.sim.controls import SCENARIOS, ControlBook
from coffwe.sim.db import LiveWriter
from coffwe.sim.estate import IST_ZONE, OUTBREAKS, SPINUP_START, Estate
from coffwe.sim.policy import CHOICES as POLICY_CHOICES
from coffwe.sim.policy import POLICIES
from coffwe.sim.policy import effective as effective_policy
from coffwe.sim.policy import validate as validate_policy

CHECKPOINT = Path("data/live/estate.pkl")
KEEP_DAYS = 14  # in-memory output history (everything older is in Postgres)
MAX_HOURS_PER_TICK = 24 * 3  # keep the service responsive when the clock races ahead
LOOKAHEAD = timedelta(hours=2)  # sensors interpolate to the next hour: simulate it first
BACKFILL_HOURS = 72  # on a fresh start, the sensors' last three days (for the twin's charts)

# The stepped clock (Phase 5, for evaluations): instead of following the wall clock, estate time
# moves one hour at a time, and only when everyone has finished with the hour before -- the
# readings it published are stored, the twin has processed every hour it can, and at the
# brains' evening hour they have planned. It runs as fast as the slowest of them, never skips
# their work, and simply waits if the computer sleeps. STEP_TIMEOUT_S is the last resort: if
# nothing moves for that long, the hour is let go anyway and counted as a stall.
STEP_TIMEOUT_S = 300.0
STARTUP_TIMEOUT_S = 1800.0  # (the twin's start: it replays a season of records first...
CATCHING_UP_H = 6  # ...then the sensors' backfill: this far behind, it's still starting up)
BRAINS_HOUR = 19  # (coffwe.brains.runner.NIGHTLY_HOUR: the evening plan)
TWIN_LAG = timedelta(minutes=20)  # (coffwe.twin.runner.ARRIVAL_LAG)
MAST_WATERMARK = """
SELECT max(m) FROM (SELECT (SELECT r.measured_at FROM sensor_readings r WHERE r.sensor_id = s.id
  AND r.received_at <= %(now)s ORDER BY r.measured_at DESC LIMIT 1) m
  FROM sensors s WHERE s.code LIKE 'WX-CORE-%%') x
"""


def twin_can_reach(now: datetime) -> datetime:
    """The furthest the twin's next_hour can be at estate time `now`: it closes an hour once
    the hour is over and TWIN_LAG more has passed (at 02:00 it can have closed 00:00-01:00)."""
    last = (now - timedelta(hours=1) - TWIN_LAG).replace(minute=0, second=0, microsecond=0)
    return last + timedelta(hours=1)


@dataclass
class LiveState:
    estate: Estate
    clock: LiveClock
    written_through: date  # every day before this one is in Postgres
    writer: LiveWriter = field(default_factory=LiveWriter)
    feed: LiveFeed | None = None


TRACK_BACKFILL_HOURS = 4


class LiveEstate:
    def __init__(
        self, db_url: str, checkpoint: Path = CHECKPOINT, seed: int = 42, sensors: bool = True
    ) -> None:
        self.sa_url = db_url  # SQLAlchemy URL (postgresql+psycopg://...)
        self.pg_url = psycopg_url(db_url)
        self.checkpoint, self.seed = checkpoint, seed
        self.sessions = sessionmaker(bind=create_engine(db_url))
        self.s: LiveState | None = None
        self.last_tick = {"hours": 0, "days_written": 0, "seconds": 0.0}
        self.sensors = sensors
        self.out: MqttOut | None = None  # the stations' radios (not pickled)
        self.lock = (
            threading.Lock()
        )  # the estate steps in a worker thread; controls come from the web
        self.stepped, self.wait_twin, self.wait_brains = False, False, False  # (STEP_TIMEOUT_S)
        self.hold = False  # stepped: paused by you
        self.mast_sent = None  # stepped: the newest mast reading published (measured time)
        self.step_since = time.time()
        self.steps = {"hours": 0, "stalls": 0, "waiting_for": None}

    # --- starting -------------------------------------------------------------------

    def start(
        self,
        fresh: bool = False,
        speed: float = 1.0,
        catch_up: bool = False,
        until: datetime | None = None,
    ) -> dict:
        if self.checkpoint.exists() and not fresh:
            self.s = pickle.loads(self.checkpoint.read_bytes())
            if self.s.estate.controls is None:  # a checkpoint from before the control book
                self.s.estate.controls = ControlBook()
            e = self.s.estate
            if e.agents is None:  # a checkpoint from before the working estate: start it now
                e.agents = AgentWorld(e)
            else:
                e.agents.ensure(e)
            how = "resumed"
            # The estate was asleep while stopped: carry on from where it got to...
            self.s.clock.set(sim=self.s.estate.now)
            if catch_up:  # ...or jump to the real date and simulate the gap
                self.s.clock.set(sim=until or real_now())
        else:
            self._bootstrap(until or real_now(), speed)
            how = "bootstrapped"
        if self.sensors:
            try:
                self.out = MqttOut()
            except (OSError, ConnectionRefusedError) as exc:
                print(f"No MQTT broker ({exc}): the estate runs, but its sensors stay silent.")
        self._publish_clock()
        return {"start": how, "estate_time": self.s.estate.now.isoformat(), **self.status()}

    def _publish_clock(self) -> None:
        c = self.s.clock
        c.publish(self.pg_url)
        if self.out is not None:
            self.out.clock(c.anchor_sim, c.anchor_wall, c.speed, c.running)

    def _bootstrap(self, now: datetime, speed: float) -> None:
        from coffwe.sim.engine import write_database

        estate = Estate(self.seed, SPINUP_START)
        today = now.astimezone(IST_ZONE).date()
        midnight = datetime.combine(today, datetime.min.time(), tzinfo=IST_ZONE)
        estate.step_until(midnight - timedelta(days=1))
        # Agents from yesterday on: the switch from the batch's dusk picking to the agents'
        # dawn crews can leave one day without a round -- better yesterday than today.
        estate.agents = AgentWorld(estate)
        estate.step_until(midnight)
        write_database(estate, today, self.sessions)  # reseed + the whole history, in bulk
        with self.sessions() as session:  # a new estate: a new audit trail
            session.connection().exec_driver_sql("TRUNCATE control_log")
            session.commit()
        writer = LiveWriter()
        writer.remember(estate)
        estate.step_until(now + LOOKAHEAD)  # today so far, and the hours just ahead
        feed = LiveFeed(self.seed)
        for back in range(min(BACKFILL_HOURS, len(estate.block_hours)), 0, -1):
            feed.add_hour(*hour_truth(estate, back))  # the sensors' recent past
        for back in range(TRACK_BACKFILL_HOURS - 1, -1, -1):
            feed.add_tracks(estate, back)  # and where everyone was (the agents keep ~6 h)
        estate.trim(today - timedelta(days=KEEP_DAYS))
        self.s = LiveState(estate, LiveClock.starting_at(now, speed), today, writer, feed)
        self.save()

    # --- running -------------------------------------------------------------------------

    def tick(self) -> dict:
        """Catch the simulation up with the clock (at most a few days per call)."""
        with self.lock:
            return self._tick()

    def _tick(self) -> dict:
        t0 = time.perf_counter()
        s = self.s
        now = s.clock.now()
        target = min(now + LOOKAHEAD, s.estate.now + timedelta(hours=MAX_HOURS_PER_TICK))
        hours = 0
        while s.estate.now < target:
            s.estate.step_hour()
            hours += 1
            if s.feed is not None:
                s.feed.sync_faults(s.estate)  # injected faults and technicians' repairs
                s.feed.add_hour(*hour_truth(s.estate))
                s.feed.add_tracks(s.estate)
                s.feed.add_scout(s.estate)  # M8: the drone's and rover's uploads
        if s.feed is not None:
            due = s.feed.due(now)  # readings whose delivery time has come
            for m in due:
                if str(m.get("sensor_code", "")).startswith("WX-CORE-"):
                    t = m["measured_at"]
                    if self.mast_sent is None or t > self.mast_sent:
                        self.mast_sent = t
            changes = s.feed.due_status(now)
            if self.out is not None:
                self.out.readings(due)
                self.out.station_status(changes)
            s.feed.stats["published"] += len(due)
        days = 0
        while s.written_through < s.estate.day:  # finished days not yet in Postgres
            with self.sessions() as session:
                s.writer.write_day(session, s.estate, s.written_through)
                session.commit()
            s.written_through += timedelta(days=1)
            days += 1
        s.estate.controls.expire(s.estate.now)
        self._log_controls()
        if days:
            s.estate.trim(s.written_through - timedelta(days=KEEP_DAYS))
            self.save()
        self.last_tick = {
            "hours": hours,
            "days_written": days,
            "seconds": round(time.perf_counter() - t0, 3),
        }
        return self.last_tick

    # --- your controls ----------------------------------------------------------------

    def add_control(
        self,
        kind: str,
        params: dict,
        start: datetime | None = None,
        days: float | None = None,
        note: str = "",
    ) -> dict:
        """Add a control to the estate's book (validated; can't start in the past)."""
        with self.lock:
            e = self.s.estate
            start = start or e.now
            end = start + timedelta(days=days) if days else None
            params, end = validate_control(kind, params, start, end)
            c = e.controls.add(kind, params, start, end, e.now, note)
            self._log_controls()
            self.save()
            return c.as_dict()

    def cancel_control(self, cid: int) -> dict:
        with self.lock:
            c = self.s.estate.controls.cancel(cid, self.s.estate.now)
            self._log_controls()
            self.save()
            return c.as_dict()

    def policies(self) -> list[dict]:
        """Every policy: its group, label, default, what's in force today, help."""
        e = self.s.estate
        now = effective_policy(e.controls, e.day)
        groups: dict[str, list] = {}
        for key, (group, label, default, help_) in POLICIES.items():
            groups.setdefault(group, []).append(
                {
                    "key": key,
                    "label": label,
                    "default": default,
                    "current": now[key],
                    "help": help_,
                    "choices": POLICY_CHOICES.get(key),
                }
            )
        return [{"group": g, "items": items} for g, items in groups.items()]

    def agents(self, behind_min: int = 3, ahead_min: int = 30) -> dict:
        """Everyone's track around 'now' (truth: the simulator's view) and today's record."""
        with self.lock:
            world = self.s.estate.agents
            if world is None:
                return {"agents": []}
            now = self.s.clock.now()
            t0 = int((now.timestamp() - behind_min * 60) * 1000)
            t1 = int((now.timestamp() + ahead_min * 60) * 1000)
            out = []
            for a in world.agents.values():
                pts = [p for p in a.track if t0 <= p[0] <= t1]
                if not pts and not a.visible:
                    continue
                out.append(
                    {
                        "key": a.key,
                        "kind": a.kind,
                        "code": a.code,
                        "role": a.role,
                        "activity": a.activity,
                        "carrying_kg": round(a.carrying, 2),
                        "x": round(a.x, 1),
                        "y": round(a.y, 1),
                        "visible": a.visible,
                        "track": pts,
                        "day": a.day,
                    }
                )
            # the scouting machines (M8): their route, from where they looked at bushes
            fleet = getattr(self.s.estate, "fleet", None)
            if fleet is not None and fleet.detections:
                tz = now.tzinfo
                lo = datetime.fromtimestamp(t0 / 1000, tz)
                hi = datetime.fromtimestamp(t1 / 1000, tz)
                for code, dev in fleet.devices.items():
                    pts = []
                    for d in reversed(fleet.detections):
                        if d["measured_at"] < lo:
                            break
                        if d["device"] == code and d["measured_at"] <= hi:
                            pts.append(d)
                    pts.reverse()
                    step = max(1, len(pts) // 120)
                    track = [
                        [
                            int(d["measured_at"].timestamp() * 1000),
                            d["x"],
                            d["y"],
                            "surveying" if dev.kind == "drone" else "scouting",
                        ]
                        for d in pts[::step]
                    ]
                    if track:
                        out.append(
                            {
                                "key": f"asset:{code}",
                                "kind": dev.kind,
                                "code": code,
                                "role": dev.kind,
                                "activity": track[-1][3],
                                "carrying_kg": 0,
                                "x": track[-1][1],
                                "y": track[-1][2],
                                "visible": True,
                                "track": track,
                                "day": {"status": dev.status, "camera": dev.camera},
                            }
                        )
            # blocks being irrigated right now (the valve and flow-meter records)
            e = self.s.estate
            plan = e._ctx.plan if e._ctx is not None else None
            irrigating = []
            clock_h = now.astimezone(IST_ZONE).hour
            if plan is not None and 6 <= clock_h < 12 and now.astimezone(IST_ZONE).date() == e.day:
                from coffwe.estate_data import BLOCKS

                irrigating = [b.code for b, mm in zip(BLOCKS, plan, strict=True) if mm > 0]
            return {
                "now_ms": int(now.timestamp() * 1000),
                "speed": self.s.clock.speed,
                "running": self.s.clock.running,
                "agents": out,
                "irrigating": irrigating,
            }

    def fertilizer(self) -> dict:
        from coffwe.sim.nutrients import DEFAULT_CALENDAR, PRODUCTS
        from coffwe.twin.knowledge import FERTILIZERS

        return {
            "calendar": self.s.estate.calendar(),
            "default": DEFAULT_CALENDAR,
            "products": {
                k: {"name": v["name"], "about": FERTILIZERS.get(k, "")} for k, v in PRODUCTS.items()
            },
        }

    def controls(self) -> list[dict]:
        return [c.as_dict() for c in reversed(self.s.estate.controls.controls)]

    def _log_controls(self) -> None:
        """Write new / changed controls into the audit trail (control_log)."""
        changed = self.s.estate.controls.drain_unlogged()
        if not changed:
            return
        import psycopg

        with psycopg.connect(self.pg_url) as c:
            for x in changed:
                c.execute(
                    "INSERT INTO control_log (control_id, side, kind, params, start_at, end_at,"
                    " created_at, note, status, result) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)"
                    " ON CONFLICT (control_id) DO UPDATE SET end_at = EXCLUDED.end_at,"
                    " status = EXCLUDED.status, result = EXCLUDED.result",
                    (
                        x.id,
                        x.side,
                        x.kind,
                        json.dumps(x.params),
                        x.start,
                        x.end,
                        x.created,
                        x.note,
                        x.status,
                        json.dumps(x.result),
                    ),
                )

    def truth_snapshot(self) -> dict[str, dict]:
        """The simulator's truth for what the twin estimates (to score it -- never fed to
        the twin). Soil water now; crop, cows and hives as of the start of today."""
        with self.lock:
            e = self.s.estate
            out: dict[str, dict] = {}
            theta = e.soil.soil / e.soil.depth_mm
            for b, v in zip(e.soil.blocks, theta, strict=True):
                out[f"block:{b.code}"] = {"soil_moisture": float(v)}
            for u in e.coffee.units:
                out[f"crop:{u.code}"] = {
                    "hanging_kg": float(u.pool.sum()),
                    "ripe_kg": u.ripe_kg,
                    "overripe_kg": u.overripe_kg,
                }
            if e.bees is not None:
                for c in e.bees.living():
                    out[f"hive:{c.hive_code}"] = {
                        "stores_kg": c.stores_kg,
                        "strength_frames": c.strength,
                    }
            if e.cattle is not None:
                for a in e.cattle.herd.values():
                    rec = {"weight_kg": a.weight_kg}
                    if a.lactating:
                        rec["milk_l_day"] = a.wood_yield(e.day)
                    out[f"animal:{a.code}"] = rec
            return out

    # --- the stepped clock -------------------------------------------------------------

    def step_clock(self) -> None:
        """Stepped mode: the clock stands still; pace() moves it on."""
        self.stepped = True
        with self.lock:
            now = self.s.clock.now()  # (on the hour: the steps are whole hours)
            self.s.clock.set(running=False, sim=now.replace(minute=0, second=0, microsecond=0))
        self._publish_clock()

    def pace(self) -> bool:
        """Move the stepped clock on an hour if everyone is done with this one."""
        if not self.stepped or self.hold:
            return False
        with self.lock:
            now = self.s.clock.now()
            if self.s.estate.now < now + LOOKAHEAD or self.s.written_through < self.s.estate.day:
                return False  # (the estate itself first: tick() hasn't caught up)
        waiting = self._waiting_for(now)
        slow = waiting and ("starting" in waiting or "daily" in waiting)  # (long, legitimately)
        limit = STARTUP_TIMEOUT_S if slow else STEP_TIMEOUT_S
        if waiting and time.time() - self.step_since < limit:
            self.steps["waiting_for"] = waiting
            return False
        if waiting:
            self.steps["stalls"] += 1
            print(
                f"stepped clock: {now:%Y-%m-%d %H:%M} let go after {limit:.0f} s"
                f" waiting for {waiting}",
                flush=True,
            )
        with self.lock:
            self.s.clock.set(sim=now + timedelta(hours=1))
        self._publish_clock()
        self.steps["hours"] += 1
        self.steps["waiting_for"] = None
        self.step_since = time.time()
        return True

    def _waiting_for(self, now: datetime) -> str | None:
        """Who isn't done with estate time `now` yet (None: everyone is)."""
        import psycopg

        local = now.astimezone(IST_ZONE)
        with psycopg.connect(self.pg_url) as c:
            if self.mast_sent is not None:
                stored = c.execute(MAST_WATERMARK, {"now": now}).fetchone()[0]
                if stored is None or stored < self.mast_sent:
                    return "ingestion (readings published but not stored yet)"
            twin = c.execute(
                "SELECT next_hour, seen, blocked, daily_done FROM twin_runs"
                " WHERE next_hour IS NOT NULL ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if twin is None and self.wait_twin:
                return "the twin (starting up)"
            if twin is not None:
                next_hour, seen, blocked, daily_done = twin
                if seen is None or seen < now:
                    return "the twin (hasn't looked at this hour yet)"
                can_reach = twin_can_reach(now)
                if next_hour < can_reach and not blocked:
                    far = can_reach - next_hour > timedelta(hours=CATCHING_UP_H)
                    return (  # (far behind: its start-up backfill -- the start-up allowance)
                        f"the twin ({'starting up: ' if far else ''}at"
                        f" {next_hour.astimezone(IST_ZONE):%d %b %H:%M}, can reach"
                        f" {can_reach.astimezone(IST_ZONE):%d %b %H:%M})"
                    )
                yesterday = local.date() - timedelta(days=1)
                midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
                closed_yesterday = next_hour >= midnight  # (it can't do a day it hasn't closed:
                # waiting for that while it waits for readings only the clock brings is a deadlock)
                if daily_done is not None and closed_yesterday and daily_done < yesterday:
                    return f"the twin's daily work (done through {daily_done})"
            if self.wait_brains and local.hour == BRAINS_HOUR:
                planned = c.execute(  # (tonight's: made at or after 19:00)
                    "SELECT count(*) FROM brain_runs WHERE kind = 'nightly' AND at >= %s",
                    (local.replace(minute=0, second=0, microsecond=0),),
                ).fetchone()[0]
                if not planned:
                    return "the brains' evening plan"
        return None

    def set_clock(self, speed: float | None = None, running: bool | None = None) -> dict:
        if self.stepped:  # (the stepped clock stays stopped; pausing holds it there)
            if running is not None:
                self.hold = not running
            return self.status()
        with self.lock:
            self.s.clock.set(speed=speed, running=running)
        self._publish_clock()
        self.save()
        return self.status()

    def status(self) -> dict:
        s = self.s
        return {
            **s.clock.as_dict(),
            "simulated_until": s.estate.now.isoformat(),
            "behind_hours": max(0.0, (s.clock.now() - s.estate.now).total_seconds() / 3600),
            **({"stepped": self.steps, "running": not self.hold} if self.stepped else {}),
            "written_through": s.written_through.isoformat(),
            "sensors": None
            if s.feed is None
            else {**s.feed.stats, "pending": len(s.feed.queue), "broker": self.out is not None},
            "last_tick": self.last_tick,
        }

    def stop(self) -> None:
        if self.s and self.s.feed is not None:
            self.s.feed.flush_labels()
        self.save()
        if self.out is not None:
            self.out.close()

    def save(self) -> None:
        """Checkpoint atomically: write a temp file, then rename over the old one."""
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.s, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, self.checkpoint)


def validate_control(kind: str, params: dict, start: datetime, end: datetime | None):
    """Check a control before it goes into an estate's book (the live one, or a what-if's
    copy): returns its cleaned parameters and its end."""
    if kind == "scenario":
        name = params.get("name")
        if name not in SCENARIOS:
            raise ValueError(f"unknown scenario {name!r}")
        end = end or start + timedelta(days=SCENARIOS[name][2])
    if kind == "sensor_fault":
        params = validate_sensor_fault(params)
    if kind == "camera_fault":
        from coffwe.sim.scouting import DEVICES

        if params.get("device") not in DEVICES or params.get("fault") not in (
            "dirty",
            "miscalibrated",
        ):
            raise ValueError(
                "camera fault: device DRONE-01 or ROVER-01, fault dirty or miscalibrated"
            )
    if kind == "outbreak" and params.get("pest") not in OUTBREAKS:
        raise ValueError(f"unknown pest or disease {params.get('pest')!r}")
    if kind == "policy":
        params = validate_policy(params)
    if kind == "fertilizer_plan":
        params = {"entries": validate_calendar(params.get("entries", []))}
    if kind == "order":
        validate_order(params)
    return params, end


def real_now() -> datetime:
    """The current real time in IST, to the hour's start (the estate steps hour by hour)."""
    return datetime.now(IST_ZONE)


def validate_calendar(entries: list[dict]) -> list[dict]:
    """A fertilizer calendar: [{month, day, product, kg_per_ha, every_years, why}, ...]."""
    from datetime import date as _date

    from coffwe.sim.nutrients import PRODUCTS

    out = []
    for e in entries:
        month, day = int(e["month"]), int(e["day"])
        _date(2026, month, day)  # raises on 31 Feb and friends
        if e["product"] not in PRODUCTS:
            raise ValueError(f"unknown fertilizer {e['product']!r}")
        kg = float(e["kg_per_ha"])
        if not 0 < kg <= 5000:
            raise ValueError("kg_per_ha must be between 0 and 5000")
        out.append(
            {
                "month": month,
                "day": day,
                "product": e["product"],
                "kg_per_ha": kg,
                "every_years": max(1, int(e.get("every_years", 1))),
                "why": str(e.get("why", ""))[:120],
            }
        )
    return out


def validate_sensor_fault(p: dict) -> dict:
    """{fault: stuck|drift|clog|battery|radio, station, sensor (for sensor faults), rate}."""
    from coffwe.estate_data import STATIONS
    from coffwe.feed.live_devices import INJECTABLE
    from coffwe.feed.truth import all_sensors

    fault = p.get("fault")
    if fault not in INJECTABLE:
        raise ValueError(f"unknown sensor fault {fault!r}; one of {list(INJECTABLE)}")
    if p.get("station") not in {s.code for s in STATIONS}:
        raise ValueError(f"unknown station {p.get('station')!r}")
    out = {"fault": fault, "station": p["station"]}
    if fault in ("stuck", "drift", "clog"):
        sensors = {s.code: s for s in all_sensors() if s.station_code == p["station"]}
        sensor = p.get("sensor")
        if fault == "clog":
            sensor = sensor or next((c for c in sensors if c.endswith("-rainfall")), None)
        if sensor not in sensors:
            raise ValueError(f"no sensor {sensor!r} on {p['station']}")
        if fault == "clog" and not sensor.endswith("-rainfall"):
            raise ValueError("only a rain gauge can clog")
        if fault in ("stuck", "drift") and sensors[sensor].measurement in (
            "rainfall",
            "rain_detected",
            "motion_events",
        ):
            raise ValueError(f"{sensor} counts events; it can't {fault}")
        out["sensor"] = sensor
    if fault == "drift":
        out["rate"] = float(p.get("rate", 0.0))
        if out["rate"] == 0:
            raise ValueError("a drift needs a rate per day, e.g. 0.01 for a soil probe")
    return out


def validate_order(p: dict) -> None:
    from coffwe.estate_data import ASSETS, BLOCKS, hive_specs

    blocks = {b.code for b in BLOCKS}
    if "block" in p and p["block"] not in blocks and p["block"] != "all":
        raise ValueError(f"unknown block {p['block']!r}")
    if (
        p.get("action") in ("irrigate", "spray", "glean", "pick", "replant", "fertilize")
        and "block" not in p
    ):
        raise ValueError(f"order {p['action']!r} needs a block")
    if p.get("action") == "sensor_service":
        from coffwe.estate_data import STATIONS
        from coffwe.feed.live_devices import JOBS

        if p.get("station") not in {s.code for s in STATIONS}:
            raise ValueError(f"unknown station {p.get('station')!r}")
        if p.get("job") not in JOBS:
            raise ValueError(f"unknown sensor job {p.get('job')!r}; one of {list(JOBS)}")
    if p.get("action") == "service" and p.get("asset") not in {a.code for a in ASSETS}:
        raise ValueError(f"unknown machine {p.get('asset')!r}")
    if p.get("action") == "hive" and p.get("hive") not in {h.code for h in hive_specs()}:
        raise ValueError(f"unknown hive {p.get('hive')!r}")
    if p.get("action") == "irrigate" and not 0 < float(p.get("mm", 25)) <= 100:
        raise ValueError("irrigation must be 1-100 mm")
