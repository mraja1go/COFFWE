"""Wildlife along the forest corridor -- the ground truth behind the motion/IR sensors.

* Background: deer, wild boar, porcupine and civets move mostly at night, so each
  corridor sensor sees a Poisson stream of passes, much higher after dark.
* Elephants: herds visit occasionally, at night, for a few hours, near one or two
  adjacent sensors. Visits are commonest in the dry season (Jan-May, when forest water
  and fodder run short) and when the coffee and jackfruit are ripe (Nov-Dec), rare in
  the monsoon. These are the events the corridor early-warning system exists for.
"""

from datetime import date, datetime, time

import numpy as np
import pandas as pd

from coffwe.estate_data import STATIONS
from coffwe.sim.climate import TIMEZONE

CORRIDOR = [s.code for s in STATIONS if s.station_type == "corridor"]
NIGHT_HOURS = set(range(19, 24)) | set(range(0, 6))
BACKGROUND_PER_H = {"night": 0.4, "day": 0.05}
ELEPHANT_VISIT_PER_NIGHT = {
    1: 0.06,
    2: 0.06,
    3: 0.06,
    4: 0.05,
    5: 0.04,
    6: 0.01,
    7: 0.01,
    8: 0.01,
    9: 0.01,
    10: 0.02,
    11: 0.04,
    12: 0.04,
}
ELEPHANT_PASSES_PER_H = 6.0


class WildlifeModel:
    """Corridor wildlife one hour at a time: elephant visits are decided at each day's
    start (they can run on past midnight); passes are Poisson draws each hour."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.k = len(CORRIDOR)
        self.pending: dict[pd.Timestamp, list[int]] = {}  # hour -> sensors elephants are at
        self.visits: list[dict] = []

    def begin_day(self, day: date) -> None:
        rng = self.rng
        if rng.random() < ELEPHANT_VISIT_PER_NIGHT[day.month]:
            begin = pd.Timestamp(
                datetime.combine(day, time(int(rng.integers(19, 24))))
            ).tz_localize(TIMEZONE)
            duration = int(rng.integers(2, 6))
            first = int(rng.integers(0, self.k))
            sensors = [first] + ([first + 1] if first + 1 < self.k and rng.random() < 0.5 else [])
            herd = int(rng.integers(2, 9))
            for h in range(duration):
                self.pending.setdefault(begin + pd.Timedelta(hours=h), []).extend(sensors)
            self.visits.append(
                {
                    "start": begin,
                    "hours": duration,
                    "herd_size": herd,
                    "stations": ",".join(CORRIDOR[s] for s in sensors),
                }
            )

    def hour(self, ts: pd.Timestamp) -> list[dict]:
        rate = np.full(self.k, BACKGROUND_PER_H["night" if ts.hour in NIGHT_HOURS else "day"])
        here = self.pending.pop(ts, [])
        elephants = np.zeros(self.k, dtype=bool)
        for s in here:
            elephants[s] = True
            rate[s] += ELEPHANT_PASSES_PER_H
        passes = self.rng.poisson(rate)
        return [
            {"station_code": CORRIDOR[i], "passes": int(passes[i]), "elephants": bool(elephants[i])}
            for i in range(self.k)
        ]


def wildlife_frame(rows: list[list[dict]], hours: pd.Index) -> pd.DataFrame:
    flat = [r for hour in rows for r in hour]
    return pd.DataFrame(flat, index=pd.Index(np.repeat(hours, len(CORRIDOR)), name="ts"))


def simulate_wildlife(start: date, end: date, rng: np.random.Generator):
    """A stretch of wildlife on its own: (hourly passes per corridor sensor, elephant visits)."""
    model = WildlifeModel(rng)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz=TIMEZONE)
    rows = []
    for ts in hours:
        if ts.hour == 0:
            model.begin_day(ts.date())
        rows.append(model.hour(ts))
    return wildlife_frame(rows, hours), model.visits
