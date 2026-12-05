"""The beekeeper's hive inspections: on the weekly round, each living colony is opened.

  frames of bees   counted frame by frame, to the nearest half frame (+-0.5)
  stores           judged by hefting the box and glancing at the capped frames: a rough
                   guess (+-35%), to the nearest 0.1 kg

Drawn from its own random stream, so keeping the record changes nothing else.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from coffwe.sim.rng import stream

FRAMES_SD = 0.5
STORES_LOG_SD = 0.35


@dataclass
class HiveInspections:
    seed: int
    rng: np.random.Generator = field(init=False)
    records: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = stream(self.seed, "hive-inspections")

    def on_day(self, day: date, bees) -> None:
        pol = getattr(bees, "pol", None) or {}
        if day.weekday() != pol.get("hive_round_day", 5):
            return
        for c in bees.living():
            frames = c.strength + self.rng.normal(0, FRAMES_SD)
            stores = c.stores_kg * self.rng.lognormal(0, STORES_LOG_SD)
            self.records.append(
                {
                    "day": day,
                    "hive_code": c.hive_code,
                    "frames": float(np.clip(round(frames * 2) / 2, 0, 10)),
                    "stores_kg": round(float(stores), 1),
                }
            )
