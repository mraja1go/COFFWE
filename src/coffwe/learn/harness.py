"""Phase 6 M1: the fast harness -- a season of the estate in minutes, brains and all.

A full run (the live estate, MQTT, ingestion, the twin's hourly filters) takes about 75 minutes
for 105 days: too slow for the hundreds of seasons that training and tuning need. The fast
harness keeps everything the brains' decisions rest on and drops what they don't:

  kept      the simulator with its people (agents); every record it writes, each day, into a
            scratch database exactly as the live estate does; the sensor feed's readings and
            the scouting machines' uploads, through ingestion's own code (its quality checks),
            and the twin's stage that turns the machines' detections into observations, hourly;
            the twin's real *daily* work -- the crop, herd and hive estimators, its alerts, the
            per-bush twin and the nightly forecasts; the brains, at 19:00, through the
            orchestrator, their orders going to the estate
  dropped   MQTT (messages go straight to ingestion); worker-tracker pings (only the app's
            movement view uses them); two parts of the twin's nightly work that no brain reads
            -- the coffee-drying forecast (72% of the twin's time: one model call per drying
            lot) and the per-bush twin's beliefs (the app's); the answer key behind each
            scouting-machine detection (for grading the machines); the twin's *hourly* soil-water
            filter and sensor
            diagnosis -- the soil-water estimate is emulated: the truth plus an error the size
            the real twin's has been (Phase 5's runs: no bias, spread 0.0034, persistent)
  clock     stepped by the harness itself: hour by hour, as fast as the work allows

Each run gets a folder (data/harness/<name>/, with links to the trained models) and a database
(coffwe_h_<name>), both made fresh.

    uv run python -m coffwe.learn harness --seed 2000 --arm brains [--start 2026-10-01] [--days 365]
"""

import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HARNESS = ROOT / "data" / "harness"
BRAINS_ON = {"brain_water": "act", "brain_harvest": "act", "brain_pest": "act", "brain_herd": "act"}
SOIL_ERROR_SD = 0.0034  # the real twin's soil-moisture error in Phase 5's runs (and its own sd)
SOIL_ERROR_RHO = 0.9  # day-to-day persistence of that error
TWIN_DAILY_HOUR = 2  # the twin's daily work for yesterday, once its last readings are in
BRAINS_HOUR = 19  # (coffwe.brains.runner.NIGHTLY_HOUR)


# --- the sensor feed, without MQTT --------------------------------------------------------


class DirectOut:
    """Stands where the live estate's MQTT radios stand: each message goes straight to
    ingestion's own handler, as the broker would have delivered it, and is stored when the
    harness flushes (once a simulated hour)."""

    def __init__(self, db_url: str) -> None:
        from coffwe.feed.ingest import Ingestor

        self.ing = Ingestor(db_url=db_url, host="", port=0, username="", password="")
        self.loop = asyncio.new_event_loop()
        self.conn = self.loop.run_until_complete(self._connect(db_url))

    async def _connect(self, url):
        import psycopg

        from coffwe.feed.ingest import Catalog

        conn = await psycopg.AsyncConnection.connect(url)
        self.ing.catalog = await Catalog.load(conn)
        await conn.commit()
        return conn

    def readings(self, messages: list[dict]) -> None:
        from coffwe.feed.schema import Reading, ScoutBatch, reading_topic, scout_topic
        from coffwe.live.feed import SITE

        for m in messages:
            if m.get("type") == "track":
                continue  # (worker trackers: only the app's movement view uses them)
            if m.get("type") == "scout":
                batch = ScoutBatch(
                    device=m["device"],
                    kind=m["kind"],
                    sent_at=m["delivered_at"],
                    detections=m["detections"],
                )
                self.ing.handle(scout_topic("CORE", m["device"]), batch.model_dump_json().encode())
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
            topic = reading_topic(SITE[m["station_code"]], m["station_code"], m["measurement"])
            self.ing.handle(topic, r.model_dump_json().encode())

    def station_status(self, changes: list[tuple[str, str]]) -> None:
        from coffwe.feed.schema import status_topic
        from coffwe.live.feed import SITE

        for st, state in changes:
            self.ing.handle(status_topic(SITE[st], st), state.encode())

    def clock(self, sim: datetime, wall: float, speed: float, running: bool) -> None:
        from coffwe.feed.schema import ClockState

        self.ing.clock = ClockState(sim_time=sim, speed=speed, running=running, wall_epoch=wall)
        self.ing._clock_dirty = True

    def flush(self) -> None:
        self.loop.run_until_complete(self.ing.flush(self.conn))

    def close(self) -> None:
        self.loop.run_until_complete(self.conn.close())
        self.loop.close()


# --- the twin's hourly soil filter, emulated ----------------------------------------------


@dataclass
class EmulatedSoil:
    """Stands in for the twin's soil-water ensemble: the truth plus an error the size and
    persistence the real twin's has had. Offers what the daily work reads (`estimate()`)."""

    rng: np.random.Generator
    err: np.ndarray = field(default=None)
    last: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        from coffwe.estate_data import BLOCKS
        from coffwe.sim.soil import SoilModel

        m = SoilModel(BLOCKS)
        self.blocks = [b.code for b in BLOCKS]
        self.fc, self.wp = m.s_fc / m.depth_mm, m.s_wp / m.depth_mm
        self.err = self.rng.normal(0, SOIL_ERROR_SD, len(BLOCKS))

    def see(self, true_theta: np.ndarray) -> None:
        """A new day's (or hour's) true soil moisture: move the error on, and estimate."""
        a = SOIL_ERROR_RHO
        self.err = a * self.err + np.sqrt(1 - a * a) * self.rng.normal(
            0, SOIL_ERROR_SD, len(self.err)
        )
        th = np.asarray(true_theta) + self.err
        avail = (th - self.wp) / (self.fc - self.wp)
        sd_av = SOIL_ERROR_SD / (self.fc - self.wp)
        self.last = {
            b: {
                "soil_moisture": (float(th[i]), SOIL_ERROR_SD),
                "available_water": (float(avail[i]), float(sd_av[i])),
                "probe_bias": (0.0, 0.0),
            }
            for i, b in enumerate(self.blocks)
        }

    def estimate(self) -> dict[str, dict]:
        return self.last

    def write(self, c, at: datetime) -> None:
        rows = [
            (at, f"block:{b}", attr, v, sd, "estimated", None)
            for b, est in self.last.items()
            for attr, (v, sd) in est.items()
            if attr != "probe_bias"
        ]
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                rows,
            )


def skip_unread_twin_work() -> None:
    """In this process only (a harness season runs in its own): the twin's nightly work that
    no brain reads is skipped -- the drying forecast and the per-bush twin -- and so is the
    answer key behind the scouting machines' detections (the detections themselves arrive
    through ingestion, as on the live estate)."""
    from coffwe.sim import db as simdb
    from coffwe.twin.forecasts import Forecaster
    from coffwe.twin.plantwin import PlantTwin

    Forecaster._drying = lambda self, *a, **k: []
    PlantTwin.daily = lambda self, *a, **k: None
    full_write_scout = simdb.write_scout
    simdb.write_scout = lambda s, e, w, detections=False: (
        full_write_scout(s, e, w, True) if detections else {"scout_labels": 0}
    )


# --- one season -------------------------------------------------------------------------


@dataclass
class Harness:
    seed: int
    arm: str  # "baseline" (the estate's own manager), "brains" (all four act, by their rules)
    # or "learned" (all four act, each by its learned version -- Phase 6 M3)
    start: date | datetime = date(2026, 10, 1)  # (a date starts at 06:00)
    days: int = 365
    name: str = ""
    brains_on: datetime | None = None  # (default: from the start)
    timings: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.name = self.name or f"s{self.seed}-{self.arm}"
        self.dir = HARNESS / self.name
        self.db = f"coffwe_h_{self.name.replace('-', '_')}"

    # the database and folder

    def urls(self) -> tuple[str, str]:
        from coffwe.feed.ingest import psycopg_url
        from coffwe.validate.run import db_url

        sa = db_url(self.db)
        return sa, psycopg_url(sa)

    def prepare(self) -> None:
        import psycopg

        from coffwe.feed.ingest import psycopg_url
        from coffwe.validate.run import db_url

        if self.dir.exists():
            shutil.rmtree(self.dir)
        (self.dir / "data").mkdir(parents=True)
        for shared in ("ml", "reference"):
            if (ROOT / "data" / shared).exists():
                (self.dir / "data" / shared).symlink_to(ROOT / "data" / shared)
        with psycopg.connect(psycopg_url(db_url("postgres")), autocommit=True) as c:
            c.execute(f"DROP DATABASE IF EXISTS {self.db} WITH (FORCE)")
            c.execute(f"CREATE DATABASE {self.db}")
        env = os.environ | {"DATABASE_URL": self.urls()[0]}
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", "head"],
            cwd=ROOT,
            env=env,
            check=True,
            capture_output=True,
        )

    def drop(self) -> None:
        import psycopg

        from coffwe.feed.ingest import psycopg_url
        from coffwe.validate.run import db_url

        with psycopg.connect(psycopg_url(db_url("postgres")), autocommit=True) as c:
            c.execute(f"DROP DATABASE IF EXISTS {self.db} WITH (FORCE)")

    # the run (in this process, with the run's folder as the working folder)

    def run(self) -> dict:
        import psycopg

        from coffwe.brains import all_brains
        from coffwe.brains.orchestrator import run as plan
        from coffwe.live.service import LiveEstate
        from coffwe.sim.estate import IST_ZONE
        from coffwe.twin.runner import TwinRunner

        os.chdir(self.dir)
        skip_unread_twin_work()
        sa, pg = self.urls()
        tm = self.timings = {
            "bootstrap": 0.0,
            "estate": 0.0,
            "ingest": 0.0,
            "twin": 0.0,
            "brains": 0.0,
        }
        t0 = time.perf_counter()
        if isinstance(self.start, datetime):
            start = self.start.astimezone(IST_ZONE)
        else:
            start = datetime.combine(self.start, datetime.min.time(), tzinfo=IST_ZONE)
            start += timedelta(hours=6)
        live = LiveEstate(
            sa, checkpoint=self.dir / "data" / "estate.pkl", seed=self.seed, sensors=False
        )
        live.start(fresh=True, until=start)
        from coffwe.twin.worldstore import ensure_world

        ensure_world(pg)  # (where every plant stands: the per-bush twin needs it; the app does it)
        live.save = lambda: None  # (no checkpoint each day: a season is run in one go)
        if live.s.feed is not None:  # (worker trackers' pings: dropped anyway, and the slowest
            live.s.feed.add_tracks = lambda *a, **k: None  # part -- a zone test per ping)
        live.out = out = DirectOut(pg)
        live.step_clock()
        out.flush()  # (the sensors' backfill)
        tm["bootstrap"] = time.perf_counter() - t0

        def policy(params: dict, note: str) -> None:
            live.add_control("policy", params, None, None, note)

        policy({"scouting_mode": "both"}, "harness: machine scouting on")
        brains = all_brains()

        def send(p):
            return live.add_control(
                "order", p.params, p.start, None, f"{p.brain} brain · {p.rule}: {p.title}"[:200]
            )

        def set_ready(brain, ready, why):
            policy({f"brain_{brain}_ready": ready}, f"{brain} brain ready: {ready} ({why})"[:200])

        soil = EmulatedSoil(np.random.default_rng([self.seed, 6]))
        twin = TwinRunner(pg, checkpoint=self.dir / "data" / "twin.pkl")
        twin.save = lambda: None
        c = psycopg.connect(pg)
        t = live.s.clock.now()
        twin.start(wait_s=0)  # (a fresh twin: replays the crop's season and the herd's weeks)
        twin.s.soil = soil
        from coffwe.twin.scoutproc import ScoutProcessor

        scouts = twin.s.scouts = twin.s.scouts or ScoutProcessor()
        scouts.seen_until = scouts.seen_until or t  # (the season's first detections on)
        on = self.brains_on.astimezone(IST_ZONE) if self.brains_on else start
        end = start + timedelta(days=self.days)
        stats = {"orders": 0, "plans": 0, "twin_days": 0}
        while t < end:
            t += timedelta(hours=1)
            if self.arm in ("brains", "learned") and on is not None and t >= on:
                engines = (
                    {f"{k}_engine": "learned" for k in BRAINS_ON} if self.arm == "learned" else {}
                )
                policy(BRAINS_ON | engines, f"harness: every brain acts ({self.arm})")
                on = None
            a = time.perf_counter()
            with live.lock:
                live.s.clock.set(sim=t)
            out.clock(t, time.time(), 1.0, False)  # (paused: the speed is only a formality)
            live.tick()
            b = time.perf_counter()
            out.flush()
            tm["estate"] += b - a
            # the twin's scouting-machine stage, hourly as on the live estate: detections
            # matched to bushes, calibrated against people's scouting, written as observations
            # (M1 found the harness without it: the Pest brain saw no rover observations)
            scouts.process(c, t)
            c.commit()
            tm["ingest"] += time.perf_counter() - b
            local = t.astimezone(IST_ZONE)
            if local.hour in (TWIN_DAILY_HOUR, BRAINS_HOUR):
                live._publish_clock()  # (estate_now() for the twin's and brains' queries)
                hours = live.s.estate.block_hours
                if len(hours) >= 3:
                    soil.see(hours[-3]["soil_moisture"])  # (the estate runs 2 h ahead)
                    soil.write(c, t)
                    c.commit()
            if local.hour == TWIN_DAILY_HOUR:
                a = time.perf_counter()
                twin._daily(c, local.date() - timedelta(days=1))
                c.commit()
                stats["twin_days"] += 1
                tm["twin"] += time.perf_counter() - a
            if local.hour == BRAINS_HOUR and self.arm in ("brains", "learned"):
                a = time.perf_counter()
                s = plan(c, t, brains, send, kind="nightly", set_ready=set_ready)
                c.commit()
                stats["plans"] += 1
                stats["orders"] += s.get("sent", 0)
                tm["brains"] += time.perf_counter() - a
        c.close()
        out.close()
        tm = {k: round(v, 1) for k, v in tm.items()}
        result = {
            "name": self.name,
            "seed": self.seed,
            "arm": self.arm,
            "start": start.isoformat(),
            "end": t.isoformat(),
            "days": self.days,
            "brains_on": self.brains_on.isoformat() if self.brains_on else None,
            "wall_s": round(time.perf_counter() - t0, 1),
            "timings_s": tm,
            **stats,
        }
        (self.dir / "result.json").write_text(json.dumps(result, indent=1))
        return result


def run_in_subprocess(
    seed: int, arm: str, start, days: int, keep_db: bool = True, brains_on=None, name: str = ""
) -> Path:
    """Prepare the database and folder, then run the season in a process of its own (the
    run changes its working folder, and the simulator holds a few GB while it runs)."""
    h = Harness(seed, arm, start, days, name=name, brains_on=brains_on)
    h.prepare()
    log = (h.dir / "harness.log").open("w")
    on = brains_on.isoformat() if brains_on else "-"
    cmd = [sys.executable, "-m", "coffwe.learn", "harness-run", str(seed), arm]
    cmd += [start.isoformat(), str(days), on, h.name]
    subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if not keep_db:
        h.drop()
    return h.dir / "result.json"


# --- the factory: many seasons, several at a time -----------------------------------------

TRAIN_SEEDS = range(2000, 2030)  # (plan: training 2000-2029)
VALIDATION_SEEDS = range(2030, 2035)  # (validation 2030-2034; the test seeds are never run here)
TEST_SEEDS = (4242, 5151, 6262, 7373, 8484, 9595)


def factory(seeds, arms=("baseline", "brains"), workers: int = 5) -> Path:
    """Run every (seed, arm) season not already done, `workers` at a time; each season
    keeps its database (coffwe_h_s<seed>_<arm>) for building datasets."""
    from concurrent.futures import ThreadPoolExecutor

    bad = sorted(set(seeds) & set(TEST_SEEDS))
    if bad:
        raise ValueError(f"test seeds are never run in the factory: {bad}")
    jobs = [
        (s, a) for s in seeds for a in arms if not (HARNESS / f"s{s}-{a}" / "result.json").exists()
    ]
    summary_path = HARNESS / "factory.json"

    def one(job):
        s, a = job
        t = time.time()
        path = run_in_subprocess(s, a, date(2026, 10, 1), 365)
        ok = path.exists()
        return {"seed": s, "arm": a, "ok": ok, "wall_min": round((time.time() - t) / 60, 1)}

    done = json.loads(summary_path.read_text()) if summary_path.exists() else []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for r in pool.map(one, jobs):
            done.append(r)
            summary_path.write_text(json.dumps(done, indent=1))
            print(json.dumps(r), flush=True)
    return summary_path


def backfill_scouting(db: str, start: datetime, end: datetime) -> dict:
    """For a season run before the harness processed the scouting machines' detections (M1's
    first factory): run the twin's scout processor over the stored detections, an estate hour
    at a time, as the live twin would have. Exact for a baseline season (the baseline manager
    never reads scouting). One difference: calibration against people's scouting may see a
    person's record up to a day earlier than the live twin would (all books are written)."""
    import psycopg

    from coffwe.feed.ingest import psycopg_url
    from coffwe.twin.scoutproc import ScoutProcessor
    from coffwe.validate.run import db_url

    sp = ScoutProcessor(seen_until=start)
    with psycopg.connect(psycopg_url(db_url(db))) as c:
        if c.execute("SELECT count(*) FROM plant_observations WHERE source = 'rover'").fetchone()[
            0
        ]:
            return {"db": db, "skipped": "already has rover observations"}
        t = start
        while t < end:
            t += timedelta(hours=1)
            sp.process(c, t)
            c.commit()
    return {"db": db, **sp.stats}
