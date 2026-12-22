"""Run the living estate and its digital twin together.

uv run python -m coffwe.live run                 # resume (or start) the estate, 1x real time
uv run python -m coffwe.live run --speed 3600    # an estate hour per real second
uv run python -m coffwe.live run --fresh         # start over: re-simulate 2026 up to today
uv run python -m coffwe.live run --catch-up      # resume, but jump the clock to today
uv run python -m coffwe.live run --no-sensors    # without the MQTT sensor feed

Then open http://127.0.0.1:8000 . Stop with Ctrl+C: the estate checkpoints every
finished day and when you stop it, and continues from there next time.

The sensors need the Mosquitto broker and the ingestion service (Phase 3). If they
aren't already running, this starts both for you (and stops them on exit); their
logs go to data/live/broker.log and data/live/ingest.log. The twin's estimators run as
a third child process (python -m coffwe.twin run; log data/live/twin.log).
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

LOGS = Path("data/live")
CHILDREN = LOGS / "children.json"  # pids of the broker / ingestion we started


def stop_children(pids: list[int]) -> None:
    """Stop each child's whole process group (the broker wrapper *and* mosquitto)."""
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError, PermissionError:
            pass
    CHILDREN.unlink(missing_ok=True)


def stop_leftovers() -> None:
    """A previous run that died hard may have left its broker / ingestion running."""
    if CHILDREN.exists():
        stop_children(json.loads(CHILDREN.read_text()))
        time.sleep(0.5)


def _listening(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex((host, port)) == 0


def start_sensor_services() -> list[subprocess.Popen]:
    """Broker (if nothing listens on its port) and ingestion, as child processes."""
    from coffwe.feed import broker

    cfg = broker.settings()
    LOGS.mkdir(parents=True, exist_ok=True)
    procs = []

    def spawn(name: str, *args: str) -> subprocess.Popen:
        log = (LOGS / f"{name}.log").open("a")
        return subprocess.Popen(
            [sys.executable, "-m", "coffwe.feed", *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # its own process group: we stop it (and mosquitto) as one
        )

    if not _listening(cfg.host, cfg.port):
        procs.append(spawn("broker", "broker", "start"))
        for _ in range(50):
            if _listening(cfg.host, cfg.port):
                break
            time.sleep(0.1)
    procs.append(spawn("ingest", "ingest"))
    CHILDREN.write_text(json.dumps([p.pid for p in procs]))
    return procs


def start_twin(procs: list[subprocess.Popen]) -> None:
    """The twin's estimators: their own process, reading only Postgres."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = (LOGS / "twin.log").open("a")
    procs.append(
        subprocess.Popen(
            [sys.executable, "-m", "coffwe.twin", "run"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    )
    CHILDREN.write_text(json.dumps([p.pid for p in procs]))


def start_brains(procs: list[subprocess.Popen], port: int) -> None:
    """Phase 5: the AI brains -- their own process; they read Postgres and act through this
    estate's API (the same checks as your orders). Each brain is off until you switch it on."""
    LOGS.mkdir(parents=True, exist_ok=True)
    log = (LOGS / "brains.log").open("a")
    procs.append(
        subprocess.Popen(
            [sys.executable, "-m", "coffwe.brains", "run"],
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=os.environ | {"COFFWE_API_URL": f"http://127.0.0.1:{port}"},
        )
    )
    CHILDREN.write_text(json.dumps([p.pid for p in procs]))


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m coffwe.live")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="run the living estate + twin web app")
    r.add_argument("--speed", type=float, default=1.0)
    r.add_argument("--fresh", action="store_true", help="discard the checkpoint, bootstrap anew")
    r.add_argument("--catch-up", action="store_true", help="jump the clock to the real date")
    r.add_argument("--no-sensors", action="store_true", help="run without the MQTT sensor feed")
    r.add_argument("--no-twin", action="store_true", help="don't start the twin's estimators")
    r.add_argument("--no-brains", action="store_true", help="don't start the AI brains (Phase 5)")
    r.add_argument("--host", default="127.0.0.1")
    r.add_argument("--port", type=int, default=8000)
    r.add_argument("--seed", type=int, default=42, help="for a fresh estate (M9 validation)")
    r.add_argument(
        "--stepped",
        action="store_true",
        help="evaluations: the clock moves an hour when everyone is done with the last",
    )
    args = parser.parse_args()

    import uvicorn
    from dotenv import load_dotenv

    from coffwe.live.service import LiveEstate
    from coffwe.twin.api import create_app

    load_dotenv()
    db_url = os.environ["DATABASE_URL"]
    if args.stepped:  # (the twin and brains look for new work often: they set the pace)
        os.environ["COFFWE_POLL_S"] = "0.05"
        os.environ["COFFWE_FLUSH_S"] = "0.05"  # (ingestion: store readings sooner)
    stop_leftovers()
    procs = [] if args.no_sensors else start_sensor_services()
    live = LiveEstate(db_url, sensors=not args.no_sensors, seed=args.seed)
    print("Starting the estate (first run: simulating 2026 up to today, ~30 s)...")
    try:
        info = live.start(fresh=args.fresh, speed=args.speed, catch_up=args.catch_up)
    except BaseException:
        stop_children([p.pid for p in procs])  # don't leave them running on a failed start
        raise
    if args.stepped:
        live.step_clock()
        live.wait_twin, live.wait_brains = not args.no_twin, not args.no_brains
        print(f"Estate {info['start']}: estate time {info['sim_time']}, stepped clock")
    else:
        print(f"Estate {info['start']}: estate time {info['sim_time']}, speed {info['speed']:g}x")
    if not args.no_twin:
        start_twin(procs)  # after the estate is up (a fresh estate has just reset the tables)
    if not args.no_brains:
        start_brains(procs, args.port)
    app = create_app(live.pg_url, live=live)
    print(f"Open http://{args.host}:{args.port}  (Ctrl+C to stop)")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        try:
            live.stop()
            print("Estate checkpointed. Bye.")
        finally:
            stop_children([p.pid for p in procs])


if __name__ == "__main__":
    main()
