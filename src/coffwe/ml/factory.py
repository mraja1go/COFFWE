"""The M6 data factory: many simulated seasons, run differently, turned into datasets.

Each seed is a different weather history (and different pests, breakdowns, people); some
seeds also run the estate differently -- no pest management, no dry-season irrigation, a
lean or a generous fertilizer plan -- so the models see the estate run well and badly.
Every run goes into a scratch folder, is turned into the datasets (ml/datasets.py), and is
deleted: only the datasets are kept, a few MB a seed, under data/ml/datasets/<task>/.

    uv run python -m coffwe.ml factory [--seeds 30] [--workers 8]
"""

import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from coffwe.ml import datasets as D
from coffwe.sim import engine
from coffwe.sim.estate import SPINUP_START
from coffwe.sim.truth import TruthStore

ROOT = Path("data/ml/datasets")
RUN_END = date(2029, 5, 1)  # spin-up 2026, then two full seasons of records (2027, 2028)
FIRST_SEED = 1000
N_TEST = 6  # the last six seeds are never trained on
TRAIN_OK_RATE = 0.05  # (fault detector: share of healthy readings kept from training seeds)

# how each seed runs the estate: (name, engine.run keyword arguments)
VARIANTS = [
    ("standard", {}),
    ("standard", {}),
    ("no-ipm", {"ipm": False}),
    ("no-irrigation", {"policy": {"dry_irrigation": False}}),
    ("lean-fertilizer", {"fertilizer_scale": 0.5}),
    ("rich-fertilizer", {"fertilizer_scale": 1.4}),
]
TASKS = (
    "soil",
    "weather",
    "pest",
    "yield",
    "fault",
    "picking",
    "machine",
    "drying",
    "milk",
    "hive",
)


def seeds(n: int) -> list[int]:
    return [FIRST_SEED + i for i in range(n)]


def test_seeds(n: int) -> list[int]:
    return seeds(n)[-N_TEST:]


def variant(seed: int) -> tuple[str, dict]:
    return VARIANTS[(seed - FIRST_SEED) % len(VARIANTS)]


def build(seed: int, test: bool) -> dict[str, int]:
    name, kw = variant(seed)
    tmp = Path(tempfile.mkdtemp(prefix=f"coffwe-ml-{seed}-"))
    try:
        store = engine.run(
            seed=seed,
            start=SPINUP_START,
            days=(RUN_END - SPINUP_START).days,
            root=tmp,
            tag=name,
            **kw,
        )
        run = store.run_dir
        s = TruthStore(run)
        obs = D.observe(run, seed)
        mast, fsb = D.daily_obs(obs)
        tw, tb = D.truth_daily(s)
        fc = s.read("regional_forecast").reset_index()
        for c in ("issued_on", "target_day"):
            fc[c] = pd.to_datetime(fc[c]).dt.date
        fc = fc.drop(columns=["day"], errors="ignore")
        twin = D.twin_soil(obs)
        crop = D.crop_replay(s, fsb, D.replay_days(s, RUN_END))  # the twin's crop filter (M4b)
        out = {
            "soil": D.soil_dataset(seed, mast, fsb, twin, tb, fc),
            "weather": D.weather_dataset(seed, mast, tw, fc),
            "pest": D.pest_dataset(seed, s, fsb, mast),
            "yield": D.yield_dataset(seed, s, mast, RUN_END, crop),
            "fault": D.fault_dataset(seed, obs, 1.0 if test else TRAIN_OK_RATE),
            # M6b
            "picking": D.picking_dataset(seed, s, crop, fc),
            "machine": D.machine_dataset(seed, s),
            "drying": D.drying_dataset(seed, s, mast, fc),
            "milk": D.milk_dataset(seed, s),
            "hive": D.hive_dataset(seed, s, mast, fc),
        }
        sizes = {}
        for task, df in out.items():
            df = df.assign(variant=name)
            (ROOT / task).mkdir(parents=True, exist_ok=True)
            df.to_parquet(ROOT / task / f"seed{seed}.parquet", index=False)
            sizes[task] = len(df)
        return sizes
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_factory(n: int = 30, workers: int = 8) -> None:
    test = set(test_seeds(n))
    todo = [s for s in seeds(n) if not (ROOT / "hive" / f"seed{s}.parquet").exists()]
    print(f"{len(todo)} of {n} seeds to build ({len(test)} held out for testing)")
    with ProcessPoolExecutor(workers) as pool:
        futs = {s: pool.submit(build, s, s in test) for s in todo}
        for s, f in futs.items():
            try:
                print(f"seed {s} ({variant(s)[0]}): {f.result()}", flush=True)
            except Exception as e:  # (one bad seed shouldn't lose the others)
                print(f"seed {s} ({variant(s)[0]}): FAILED {type(e).__name__}: {e}", flush=True)


def load(task: str, which: str = "all", n: int = 30) -> pd.DataFrame:
    test = set(test_seeds(n))
    frames = [pd.read_parquet(p) for p in sorted((ROOT / task).glob("seed*.parquet"))]
    d = pd.concat(frames, ignore_index=True)
    if which == "train":
        return d[~d.seed.isin(test)].reset_index(drop=True)
    if which == "test":
        return d[d.seed.isin(test)].reset_index(drop=True)
    return d
