"""The M9 end-to-end validation run: a brand-new estate through the whole pipeline.

A fresh estate (its own seed) runs as the live service does -- simulator -> sensors, trackers
and scouting machines -> MQTT -> ingestion -> TimescaleDB -> the twin (estimates, diagnosis,
alerts, forecasts, the per-plant twin) -- at high speed for ~90 estate days, entirely apart
from your live estate:

  database    coffwe_validate (created, migrated; the bootstrap seeds it)
  broker      its own Mosquitto on port 1884 (same access rules)
  web         port 8100
  files       its own working folder, data/validate/run/ (checkpoints, labels, logs), with
              links to the shared trained models

Along the way it records how fast it runs and how far behind it falls, memory and database
size; every 10 estate days it captures the twin's scores; at day 30 it keeps a copy of the
estate's and the twin's state (for the what-if hindsight check). Everything lands in
data/validate/run/ for `python -m coffwe.validate report`.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
VAL = ROOT / "data" / "validate"
RUN = VAL / "run"
DB_NAME = "coffwe_validate"
MQTT_PORT = 1884
WEB_PORT = 8100
SEED = 4242
SPEED = 1800.0
DAYS = 90
SNAPSHOT_DAY = 30
CAPTURE_EVERY = 10
CAPTURES = (
    "twin/score",
    "twin/diagnosis",
    "twin/scouting",
    "twin/scoreboard",
    "twin/forecasts",
    "twin/alerts",
    "estate",
)


# Phase 5 M4: the paired evaluation -- the same seed run twice, side by side, each apart from
# the other and from the live estate. "brains": every brain acts; "baseline": the estate's own
# manager (the brains off).
ARMS = {
    "baseline": {"db": "coffwe_p5_baseline", "web": 8101, "mqtt": 1885, "dir": "p5-baseline"},
    "brains": {"db": "coffwe_p5_brains", "web": 8102, "mqtt": 1886, "dir": "p5-brains"},
}
BRAINS_ON = {"brain_water": "act", "brain_harvest": "act", "brain_pest": "act", "brain_herd": "act"}
WARMUP_DAYS = 5  # the brains take over once the twin has warmed up (a cold twin has no estimates)
MAX_BEHIND_H = 12.0  # further behind its clock than this (the Mac slept, or the machine can't keep
# up) and the run is no longer what it claims: it stops and says so, rather than carry on
# (P5 M4: after a sleep the clock was months ahead, and a race to catch up skipped the
# brains' evening plans for those days)
ARM: str | None = None


def configure(arm: str | None, seed: int | None = None) -> None:
    """Point this process at one arm of the paired evaluation (None = the M9 run); another
    seed gets its own database and folder (so earlier results stay)."""
    global RUN, DB_NAME, WEB_PORT, MQTT_PORT, ARM, SEED
    if arm is None:
        return
    a = ARMS[arm]
    tag = "" if seed in (None, 4242) else f"_s{seed}"
    SEED = seed or 4242
    offset = 0 if not tag else 10 + SEED % 100  # (own ports: seeds can run side by side)
    ARM, RUN, DB_NAME, WEB_PORT, MQTT_PORT = (
        arm,
        VAL / (a["dir"] + tag.replace("_", "-")),
        a["db"] + tag,
        a["web"] + offset,
        a["mqtt"] + offset,
    )


def db_url(name: str | None = None) -> str:
    name = name or DB_NAME
    from dotenv import load_dotenv
    from sqlalchemy.engine import make_url

    load_dotenv(ROOT / ".env")
    return (
        make_url(os.environ["DATABASE_URL"])
        .set(database=name)
        .render_as_string(hide_password=False)
    )


def _psql_url(url: str) -> str:
    from coffwe.feed.ingest import psycopg_url

    return psycopg_url(url)


def prepare() -> dict:
    """A clean slate: the folder, the database, the broker's config."""
    import psycopg

    if RUN.exists():
        shutil.rmtree(RUN)
    (RUN / "data").mkdir(parents=True)
    for shared in ("ml", "reference"):  # (the trained models; reference weather)
        if (ROOT / "data" / shared).exists():
            (RUN / "data" / shared).symlink_to(ROOT / "data" / shared)
    with psycopg.connect(_psql_url(db_url("postgres")), autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {DB_NAME} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {DB_NAME}")
    env = os.environ | {"DATABASE_URL": db_url()}
    subprocess.run(
        [sys.executable, "-m", "alembic", "upgrade", "head"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
    )
    from coffwe.feed import broker

    passwords = broker.settings().passwords
    broker.write_config(RUN / "mosquitto", MQTT_PORT, passwords)
    return env | {"MQTT_PORT": str(MQTT_PORT), "COFFWE_MOSQUITTO_DIR": str(RUN / "mosquitto")}


def api(path: str, method: str = "GET", body: dict | None = None, tries: int = 5):
    """Call the run's web API; a failed call is retried (a passing error isn't the run's end)."""
    for attempt in range(tries):
        try:
            return _api(path, method, body)
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(3)


def _api(path: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(
        f"http://127.0.0.1:{WEB_PORT}/api/{path}",
        method=method,
        data=json.dumps(body).encode() if body else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _rss_mb(pid: int) -> float:
    """Resident memory of a process and its children (MB), via ps."""
    out = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,rss="], capture_output=True, text=True
    ).stdout
    rows = [tuple(int(x) for x in line.split()) for line in out.splitlines() if line.strip()]
    kids, todo, total = {}, [pid], 0
    for p, pp, _ in rows:
        kids.setdefault(pp, []).append(p)
    rss = {p: r for p, _, r in rows}
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total / 1024


def _db_mb() -> float:
    import psycopg

    with psycopg.connect(_psql_url(db_url())) as c:
        return c.execute("SELECT pg_database_size(current_database())").fetchone()[0] / 2**20


def run(
    days: int = DAYS, speed: float = SPEED, stepped: bool = False, warmup: float = WARMUP_DAYS
) -> Path:
    """`stepped`: the estate's clock moves an hour only when the sensors' data is stored, the
    twin has caught up and (at 19:00) the brains have planned -- as fast as the computer allows,
    and immune to sleep. Otherwise it follows the wall clock at `speed`."""
    env = prepare()
    log = (RUN / "live.log").open("w")
    t_wall = time.time()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "coffwe.live",
            "run",
            "--fresh",
            "--speed",
            str(speed),
            "--port",
            str(WEB_PORT),
            "--seed",
            str(SEED),
            *(["--stepped"] if stepped else []),
        ],
        cwd=RUN,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    manifest = {
        "arm": ARM,
        "seed": SEED,
        "speed": None if stepped else speed,
        "clock": "stepped" if stepped else "wall",
        "warmup_days": warmup,
        "days": days,
        "started_wall": datetime.now().isoformat(),
        "samples": [],
        "captures": {},
        "snapshot": None,
    }
    try:
        for _ in range(600):  # the bootstrap: simulate to "today", write it all, start up
            try:
                e = api("estate")
                if e.get("sim_time"):
                    break
            except Exception:
                pass
            time.sleep(2)
        boot = time.time() - t_wall
        api(
            "estate/controls",
            "POST",
            {
                "kind": "policy",
                "params": {"scouting_mode": "both"},
                "note": "validation: machine scouting on",
            },
        )
        start = datetime.fromisoformat(api("estate")["sim_time"])
        manifest |= {"start": start.isoformat(), "bootstrap_s": round(boot, 1)}
        next_capture = CAPTURE_EVERY
        while True:
            time.sleep(2 if stepped else 15)  # (stepped: an estate day can pass in ~20 s)
            e = api("estate")
            now = datetime.fromisoformat(e["sim_time"])
            day = (now - start).total_seconds() / 86400
            manifest["samples"].append(
                {
                    "wall_s": round(time.time() - t_wall, 1),
                    "estate_day": round(day, 3),
                    "behind_h": e.get("behind_hours"),
                    "rss_mb": round(_rss_mb(proc.pid), 1),
                    "db_mb": round(_db_mb(), 1),
                    "error": e.get("error"),
                    **({"stalls": e["stepped"]["stalls"]} if e.get("stepped") else {}),
                }
            )
            if (e.get("behind_hours") or 0) > MAX_BEHIND_H:
                manifest["aborted"] = (
                    f"{e['behind_hours']:.0f} estate hours behind the clock at estate day {day:.1f}"
                    " (did the computer sleep?): stopped"
                )
                break
            if ARM == "brains" and not manifest.get("brains_on") and day >= warmup:
                api(
                    "estate/controls",
                    "POST",
                    {"kind": "policy", "params": BRAINS_ON, "note": "validation: every brain acts"},
                )
                manifest["brains_on"] = now.isoformat()
            if manifest["snapshot"] is None and day >= SNAPSHOT_DAY:
                snap = RUN / "snapshot"
                snap.mkdir(exist_ok=True)
                shutil.copy(RUN / "data" / "live" / "estate.pkl", snap / "estate.pkl")
                if (RUN / "data" / "twin" / "twin.pkl").exists():
                    shutil.copy(RUN / "data" / "twin" / "twin.pkl", snap / "twin.pkl")
                manifest["snapshot"] = now.isoformat()
            if day >= next_capture or day >= days:
                manifest["captures"][f"{int(day)}"] = _capture()
                next_capture += CAPTURE_EVERY
            (RUN / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
            if day >= days:
                break
        # let the twin finish its last days before grading
        api("estate/clock", "POST", {"running": False})
        time.sleep(90)
        manifest["captures"]["final"] = _capture()
        manifest["end"] = api("estate")["sim_time"]
    finally:
        manifest["wall_s"] = round(time.time() - t_wall, 1)
        (RUN / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
        os.killpg(proc.pid, signal.SIGINT)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
        _stop_children()
    return RUN / "manifest.json"


def _capture() -> dict:
    out = {}
    for path in CAPTURES:
        try:
            out[path] = api(path)
        except Exception as e:  # (recorded, not fatal)
            out[path] = {"error": str(e)}
    return out


def _stop_children() -> None:
    kids = RUN / "data" / "live" / "children.json"
    if kids.exists():
        for pid in json.loads(kids.read_text()):
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError, PermissionError:
                pass
