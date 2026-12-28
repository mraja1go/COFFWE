"""Phase 6 command line.

uv run python -m coffwe.learn harness --seed 2000 --arm brains [--start 2026-10-01] [--days 365]
    one season in the fast harness (folder data/harness/s<seed>-<arm>/, database coffwe_h_...)
uv run python -m coffwe.learn factory [--seeds 2000-2034] [--workers 5]
    every training and validation season, under the baseline and the brains (resumable)
uv run python -m coffwe.learn agree 4242
    the harness's decisions and outcomes against Phase 5's full run of the same seed
"""

import argparse
import json
from datetime import date


def _when(s: str):
    """A date (2026-12-01) or a date and time (2026-12-23T13:00+05:30; India time if none)."""
    from datetime import datetime

    if "T" not in s:
        return date.fromisoformat(s)
    t = datetime.fromisoformat(s)
    if t.tzinfo is None:
        from coffwe.sim.estate import IST_ZONE

        t = t.replace(tzinfo=IST_ZONE)
    return t


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m coffwe.learn")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("harness", help="one season in the fast harness")
    h.add_argument("--seed", type=int, required=True)
    h.add_argument("--arm", choices=["baseline", "brains", "learned"], required=True)
    h.add_argument(
        "--start", type=_when, default=date(2026, 10, 1), help="a date, or date and time"
    )
    h.add_argument("--brains-on", type=_when, default=None, help="when the brains take over")
    h.add_argument("--name", default="", help="the run's folder and database name")
    h.add_argument("--days", type=int, default=365)
    h.add_argument("--drop-db", action="store_true", help="delete the scratch database after")
    f = sub.add_parser("factory", help="many seasons in the harness, several at a time")
    f.add_argument("--seeds", default="2000-2034", help="a range like 2000-2034")
    f.add_argument("--arms", default="baseline,brains")
    f.add_argument("--workers", type=int, default=5)
    d = sub.add_parser("datasets", help="build a task's dataset from the factory's seasons")
    d.add_argument("task", choices=["borer", "machine", "hive", "rust", "crop", "water"])
    d.add_argument("--arms", default="baseline")
    sub.add_parser("nowcast", help="train and judge the borer nowcast")
    sub.add_parser("machines", help="train and judge the machine-breakdown model")
    sub.add_parser("hives", help="train and judge the hive-stores forecast")
    sub.add_parser("risk", help="train and judge the pest-risk forecasts")
    sub.add_parser("crop", help="train and judge the pickable-tomorrow model")
    sub.add_parser("water", help="train and judge the available-water model")
    cp = sub.add_parser(
        "compare", help="baseline, rule brains and learned brains on the same seasons"
    )
    cp.add_argument("--seeds", default="2030-2034")
    g = sub.add_parser("agree", help="the harness against a full run of the same seed")
    g.add_argument("seed", type=int)
    r = sub.add_parser("harness-run")  # (internal: the season itself, in its own process)
    r.add_argument("seed", type=int)
    r.add_argument("arm")
    r.add_argument("start", type=_when)
    r.add_argument("days", type=int)
    r.add_argument("brains_on")
    r.add_argument("name")
    a = ap.parse_args()
    if a.cmd == "factory":
        from coffwe.learn.harness import factory

        lo, _, hi = a.seeds.partition("-")
        seeds = range(int(lo), int(hi or lo) + 1)
        print(factory(seeds, tuple(a.arms.split(",")), a.workers))
        return
    if a.cmd == "datasets":
        from coffwe.learn.datasets import build

        print(build(a.task, tuple(a.arms.split(","))))
        return
    if a.cmd == "nowcast":
        from coffwe.learn.nowcast import train_and_judge

        print(json.dumps(train_and_judge(), indent=1))
        return
    if a.cmd == "machines":
        from coffwe.learn.machines import train_and_judge as machines

        print(json.dumps(machines(), indent=1))
        return
    if a.cmd == "hives":
        from coffwe.learn.hives import train_and_judge as hives

        print(json.dumps(hives(), indent=1))
        return
    if a.cmd == "risk":
        from coffwe.learn.risk import train_and_judge as risk

        print(json.dumps(risk(), indent=1))
        return
    if a.cmd == "crop":
        from coffwe.learn.crop import train_and_judge as crop

        print(json.dumps(crop(), indent=1))
        return
    if a.cmd == "water":
        from coffwe.learn.water import train_and_judge as water

        print(json.dumps(water(), indent=1))
        return
    if a.cmd == "compare":
        from coffwe.learn.compare import main as compare

        lo, _, hi = a.seeds.partition("-")
        print(compare(range(int(lo), int(hi or lo) + 1)).read_text())
        return
    if a.cmd == "agree":
        from coffwe.learn.agree import main as agree

        print(agree(a.seed).read_text())
        return
    if a.cmd == "harness":
        from coffwe.learn.harness import run_in_subprocess

        path = run_in_subprocess(a.seed, a.arm, a.start, a.days, not a.drop_db, a.brains_on, a.name)
        print(path.read_text() if path.exists() else f"no result: see {path.parent}/harness.log")
    else:
        from dotenv import load_dotenv

        from coffwe.learn.harness import ROOT, Harness

        load_dotenv(ROOT / ".env")
        on = None if a.brains_on == "-" else _when(a.brains_on)
        h = Harness(a.seed, a.arm, a.start, a.days, name=a.name, brains_on=on)
        print(json.dumps(h.run(), indent=1), flush=True)


if __name__ == "__main__":
    main()
