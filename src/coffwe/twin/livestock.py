"""Cows and hives: what the twin believes about each animal and colony, from the books.

Milk (per cow) -- a classic Kalman filter, one number per cow
  The breed's lactation curve (Wood's curve, the simulator's) says how much a cow should
  give t days after calving (the calving is in the breeding records). Each cow differs
  from the curve by her own level m (log scale), which drifts slowly. Every day's
  milkings (morning + evening) correct m. Because everything is linear in log(litres),
  the textbook Kalman equations apply exactly -- no ensemble needed:

      predict   m stays, its variance P grows by Q (she may be drifting)
      update    K = P / (P + R);  m += K (log litres - log curve - m);  P *= (1 - K)

  A day far below what she should give (mastitis, illness) isn't noise: it's flagged
  as an event and *not* learnt as her new level.

Weight (per cow) -- a scalar Kalman filter
  Calves grow at the breed's daily gain; adults hold steady. The monthly weigh-in on the
  scale corrects it; in between, the +- widens.

Hives (per colony) -- an ensemble Kalman filter around the simulator's bee physics
  Strength (frames of bees) grows in a nectar flow and shrinks in a dearth; stores fill
  when bees can forage (no heavy rain) and are eaten daily. The twin knows the flow
  calendar, the rain gauge, the coffee bloom (blossom diary), every honey harvest and every
  feeding of sugar syrup (the beekeeper's feeding log);
  each member has its own foraging efficiency. The beekeeper's weekly inspection
  (frames counted +-0.5, stores hefted +-35%) corrects it.
"""

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from coffwe.sim.livestock import (
    BREEDS,
    COFFEE_BLOOM_BOOST,
    DEARTH_DECLINE_PER_DAY,
    EAT_KG_PER_FRAME_DAY,
    FORAGE_KG_PER_FRAME_DAY,
    GROWTH_PER_DAY,
    MAX_FRAMES,
    NO_FORAGING_RAIN_MM,
    SUPER_CAPACITY_KG,
    BeeModel,
)

MILK_LEVEL_PRIOR_SD = 0.3
MILK_DRIFT_SD = 0.02  # per day
MILK_DAY_SD = 0.06  # one day's litres around her expected yield (log)
MILK_GATE = 4.0  # one day this far below her normal...
MILK_RUN_SIGMA, MILK_RUN_DAYS = 2.5, 2  # ...or this far, this many days running
MILK_EPISODE_MAX_DAYS = 10  # still low after this long: it's her new normal, learn it
WEIGHT_PRIOR_SD = 20.0
WEIGHT_DRIFT_SD = 0.3  # kg per day
SCALE_SD = 1.0
GROWING_DAYS = 700
HIVE_MEMBERS = 30
FORAGE_SD = 0.25  # each member's foraging efficiency (log sd)
STRENGTH_NOISE, STORES_NOISE = 0.02, 0.03  # per day
INSPECT_FRAMES_SD, INSPECT_STORES_LOG_SD = 0.5, 0.35


def wood(breed: str, days_in_milk: int) -> float:
    p = BREEDS[breed]
    t = max(days_in_milk, 1)
    return p.wood_a * t**p.wood_b * math.exp(-p.wood_c * t)


@dataclass
class Cow:
    code: str
    breed: str
    born_on: date
    m: float = 0.0
    p: float = MILK_LEVEL_PRIOR_SD**2
    weight: float | None = None
    wp: float = WEIGHT_PRIOR_SD**2
    calved_on: date | None = None
    lactating: bool = False
    low_run: int = 0  # days running well below her normal
    pending: tuple | None = None  # her (m, p) before the first low day
    episode: dict | None = None  # the milk-drop event under way

    def expected_litres(self, day: date) -> tuple[float, float]:
        if not self.lactating or self.calved_on is None:
            return 0.0, 0.0
        mean = wood(self.breed, (day - self.calved_on).days) * math.exp(self.m)
        return mean, mean * math.sqrt(self.p)


@dataclass
class Colony:
    hive: str
    strength: np.ndarray
    stores: np.ndarray
    forage: np.ndarray


@dataclass
class LivestockFilter:
    seed: int = 13
    cows: dict[str, Cow] = field(default_factory=dict)
    hives: dict[str, Colony] = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)
    rng: np.random.Generator = field(init=False)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    # --- cows --------------------------------------------------------------------------

    def cow(self, code: str, breed: str, born_on: date) -> Cow:
        if code not in self.cows:
            self.cows[code] = Cow(code, breed, born_on)
        return self.cows[code]

    def calved(self, code: str, day: date) -> None:
        c = self.cows[code]
        c.calved_on, c.lactating = day, True

    def dried_off(self, code: str) -> None:
        self.cows[code].lactating = False

    def milk_day(self, day: date, litres: dict[str, float]) -> None:
        for code, c in self.cows.items():
            c.p += MILK_DRIFT_SD**2  # predict: her level may have drifted
            got = litres.get(code)
            if got is None or c.calved_on is None or got <= 0:
                continue
            c.lactating = True
            curve = wood(c.breed, (day - c.calved_on).days)
            innov = math.log(got) - math.log(curve) - c.m
            s = c.p + MILK_DAY_SD**2
            z = innov / math.sqrt(s)
            c.low_run = c.low_run + 1 if z < -MILK_RUN_SIGMA else 0
            flagged = z < -MILK_GATE or c.low_run >= MILK_RUN_DAYS
            if flagged and (c.episode is None or c.episode["days"] < MILK_EPISODE_MAX_DAYS):
                short = round(got - curve * math.exp(c.m), 2)
                if c.episode is None:  # not noise: something's up -- one event per episode
                    c.episode = {
                        "at": day,
                        "entity": f"animal:{code}",
                        "kind": "milk drop",
                        "amount": short,
                        "unit": "L",
                        "days": 1,
                    }
                    self.events.append(c.episode)
                else:
                    c.episode["days"] += 1
                    c.episode["amount"] = round(c.episode["amount"] + short, 2)
                if c.low_run == MILK_RUN_DAYS and c.pending:  # unlearn the first low day
                    c.m, c.p = c.pending
                continue
            if not flagged:
                c.episode = None
            if c.low_run == 1:
                c.pending = (c.m, c.p)  # (in case tomorrow shows this was the start of a drop)
            k = c.p / s
            c.m += k * innov
            c.p *= 1 - k

    def weight_day(self, day: date, weighed: dict[str, float]) -> None:
        for code, c in self.cows.items():
            if c.weight is not None:
                if (day - c.born_on).days < GROWING_DAYS:
                    c.weight += BREEDS[c.breed].calf_gain_kg_per_day
                c.wp += WEIGHT_DRIFT_SD**2
            w = weighed.get(code)
            if w is None:
                continue
            if c.weight is None:
                c.weight, c.wp = w, SCALE_SD**2
                continue
            k = c.wp / (c.wp + SCALE_SD**2)
            c.weight += k * (w - c.weight)
            c.wp *= 1 - k

    # --- hives -------------------------------------------------------------------------

    def colony(self, hive: str, frames: float = 3.0, stores: float = 1.0) -> Colony:
        if hive not in self.hives:
            n = HIVE_MEMBERS
            self.hives[hive] = Colony(
                hive,
                np.clip(frames + self.rng.normal(0, 1.0, n), 0.5, MAX_FRAMES),
                np.clip(stores * self.rng.lognormal(0, 0.6, n), 0, SUPER_CAPACITY_KG),
                self.rng.lognormal(0, FORAGE_SD, n),
            )
        return self.hives[hive]

    def hive_day(
        self,
        day: date,
        rain_mm: float,
        coffee_bloom: float,
        harvested: dict,
        fed: dict | None = None,
    ) -> None:
        flow_code, flow = BeeModel.flow_on(day)
        if flow_code and flow_code.endswith("COFFEE"):
            flow *= 1 + COFFEE_BLOOM_BOOST * coffee_bloom
        foraging = rain_mm < NO_FORAGING_RAIN_MM
        for h in self.hives.values():
            n = len(h.strength)
            if flow >= 1:
                h.strength = h.strength + GROWTH_PER_DAY * min(flow, 2) * (
                    1 - h.strength / MAX_FRAMES
                )
            else:
                h.strength = h.strength - DEARTH_DECLINE_PER_DAY
            h.strength = np.clip(
                h.strength + self.rng.normal(0, STRENGTH_NOISE, n), 0.5, MAX_FRAMES
            )
            gathered = FORAGE_KG_PER_FRAME_DAY * h.forage * h.strength * flow if foraging else 0.0
            h.stores = h.stores + gathered - EAT_KG_PER_FRAME_DAY * h.strength
            h.stores = h.stores - harvested.get(h.hive, 0.0)
            h.stores = h.stores + (fed or {}).get(h.hive, 0.0)  # sugar syrup, from the feeding log
            h.stores = np.clip(h.stores + self.rng.normal(0, STORES_NOISE, n), 0, SUPER_CAPACITY_KG)

    def inspect(self, hive: str, frames: float, stores_kg: float) -> None:
        if hive not in self.hives:
            self.colony(hive, frames, max(stores_kg, 0.1))
        h = self.hives[hive]
        n = len(h.strength)
        x = np.column_stack([h.strength, h.stores, np.log(h.forage)])
        hx = np.column_stack([h.strength, np.log(h.stores + 0.1)])
        y = np.array([frames, math.log(stores_kg + 0.1)])
        r = np.array([INSPECT_FRAMES_SD**2, INSPECT_STORES_LOG_SD**2])
        xa, ha = x - x.mean(0), hx - hx.mean(0)
        gain = (xa.T @ ha / (n - 1)) @ np.linalg.inv(ha.T @ ha / (n - 1) + np.diag(r))
        x = x + (y + self.rng.normal(0, np.sqrt(r), (n, 2)) - hx) @ gain.T
        h.strength = np.clip(x[:, 0], 0.5, MAX_FRAMES)
        h.stores = np.clip(x[:, 1], 0, SUPER_CAPACITY_KG)
        h.forage = np.exp(np.clip(x[:, 2], -1.5, 1.5))

    def colony_ended(self, hive: str) -> None:
        self.hives.pop(hive, None)

    # --- the twin's view -------------------------------------------------------------

    def estimate(self, day: date) -> dict[str, dict]:
        out = {}
        for code, c in self.cows.items():
            e = {}
            if c.lactating and c.calved_on is not None:
                e["milk_l_day"] = c.expected_litres(day)
            if c.weight is not None:
                e["weight_kg"] = (c.weight, math.sqrt(c.wp))
            if e:
                out[f"animal:{code}"] = e
        for hive, h in self.hives.items():
            out[f"hive:{hive}"] = {
                "strength_frames": (float(h.strength.mean()), float(h.strength.std())),
                "stores_kg": (float(h.stores.mean()), float(h.stores.std())),
            }
        return out
