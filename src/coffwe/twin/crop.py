"""Ripe crop per block and variety: an ensemble Kalman filter around the simulator's own
coffee physics (ripening on degree-days, the ripe pool ageing to over-ripe and falling).

What the twin knows from the estate's books: when each block blossomed and roughly how
much (the blossom diary), the October crop count, weekly ripeness scouting, and every
day's picking register (bushes covered, kg weighed). Temperatures come from the field
stations (climate normals for days without readings).

What it doesn't know -- each ensemble member carries its own guess of:

  factor    the crop the flowers will make, relative to the variety's potential
            (fruit set, berry fill, this year's vigour, nutrition, pests -- all lumped)
  timing    a multiplier on the degree-days the variety needs to ripen
  pool      the ripe and over-ripe cherry hanging now, by age (days since it ripened)

Every day each member ripens its cohorts into its pool, ages the pool (the oldest
over-ripe cherry falls) and takes off the day's weighed picks. Then the records pull
the members toward what was seen, each through its own observation:

  crop count         log(kg per bush x bushes)   ~ log(crop still to come)       +-14%
  ripeness scouting  ripe and over-ripe shares    ~ the pool vs the mature green  +-binomial
  picking register   log(kg per bush x bushes)   ~ log(ripe + over-ripe hanging)  +-50%

(The register's kg per bush is what was hanging on the bushes the crew covered; pickers
go first to the reddest bushes, so it's noisy -- hence the wide +-.)
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
from scipy.stats import norm

from coffwe.estate_data import BLOCKS
from coffwe.sim import climate as C
from coffwe.sim.coffee import (
    BASE_TEMP_C,
    CURRENT_SEASON_MIN_AGE_DAYS,
    OVERRIPE_DAYS,
    RIPE_DAYS,
    RIPENING_SPREAD,
    VARIETIES,
    shade_yield_factor,
)
from coffwe.sim.soil import SHADE_MIDDAY_COOLING_C

N_MEMBERS = 40
FACTOR_PRIOR = (np.log(0.8), 0.30)  # log-normal: set x fill x vigour x nutrition x pests
TIMING_PRIOR_SD = 0.03
SHARE_EYE_SD = 0.15  # the diary's "% blossom" is an eyeball estimate
COUNT_LOG_SD = 0.14
REGISTER_LOG_SD = 0.5  # pickers go to the reddest bushes first: kg per bush is a rough guide
SCOUT_EFFECTIVE_N = 126  # 300 berries on 10 bushes: bushes differ, so worth ~126 independent
AGES = RIPE_DAYS + OVERRIPE_DAYS
BLOCK = {b.code: b for b in BLOCKS}


# Mean daily solar radiation (W/m2) by month at ~1,250 m in the Western Ghats: published
# radiation normals, for days the mast's pyranometer didn't cover.
SOLAR_NORMAL_WM2 = (230, 260, 270, 260, 245, 170, 165, 175, 190, 205, 210, 210)


def block_from_mast(
    block_code: str, mast_tmean: float, solar_wm2: float | None = None, day: date | None = None
) -> float:
    """The mast's daily mean temperature, moved into a block: cooler higher up (lapse
    rate), and cooler under shade the sunnier the day (the canopy shades the bushes'
    air -- the same physics the simulator's soil model uses)."""
    b = BLOCK[block_code]
    elev = (b.elevation_min_m + b.elevation_max_m) / 2
    if solar_wm2 is None:
        solar_wm2 = SOLAR_NORMAL_WM2[(day.month if day else 1) - 1]
    cooling = SHADE_MIDDAY_COOLING_C * b.shade_pct / 100 * solar_wm2 / 1000
    return mast_tmean + C.LAPSE_RATE_C_PER_M * (elev - C.REFERENCE_ELEVATION_M) - cooling


def normal_tmean(block_code: str, day: date) -> float:
    """Climate-normal daily mean temperature for a block (lapse rate from the mast)."""
    b = BLOCK[block_code]
    doy = np.array([day.timetuple().tm_yday])
    t = float(C.interpolate_monthly(C.NORMALS.tmean_c, doy)[0])
    elev = (b.elevation_min_m + b.elevation_max_m) / 2
    return t + C.LAPSE_RATE_C_PER_M * (elev - C.REFERENCE_ELEVATION_M)


@dataclass
class Cohort:
    opened_on: date
    share: np.ndarray  # (n,) share of the bud load, each member's reading of the diary
    degree_days: float = 0.0
    ripened: np.ndarray | None = None  # (n,) share ripened so far

    def age(self, day: date) -> int:
        return (day - self.opened_on).days


@dataclass
class UnitCrop:
    code: str  # "B4-AR"
    plants: int
    n: int
    rng: np.random.Generator
    factor: np.ndarray = field(init=False)
    timing: np.ndarray = field(init=False)
    pool: np.ndarray = field(init=False)  # (n, AGES)
    cohorts: list[Cohort] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.factor = np.exp(self.rng.normal(*FACTOR_PRIOR, self.n))
        self.timing = np.exp(self.rng.normal(0, TIMING_PRIOR_SD, self.n))
        self.pool = np.zeros((self.n, AGES))

    @property
    def block(self) -> str:
        return self.code.split("-")[0]

    @property
    def variety(self) -> str:
        return self.code.split("-")[1]

    def potential(self) -> float:
        p = VARIETIES[self.variety]
        return (
            self.plants * p.potential_kg_per_plant * shade_yield_factor(BLOCK[self.block].shade_pct)
        )

    def _ripened(self, c: Cohort) -> np.ndarray:
        target = VARIETIES[self.variety].ripening_dd * self.timing
        return norm.cdf(c.degree_days, target, RIPENING_SPREAD * target)

    def green(self, day: date, mature_only: bool = True) -> np.ndarray:
        """(n,) green crop still to ripen (the current season's, if mature_only)."""
        out = np.zeros(self.n)
        for c in self.cohorts:
            if mature_only and c.age(day) < CURRENT_SEASON_MIN_AGE_DAYS:
                continue
            out += self.potential() * c.share * self.factor * (1 - c.ripened)
        return out

    # --- the daily physics -------------------------------------------------------------

    def blossom(self, day: date, opened_pct: float) -> None:
        share = opened_pct / 100 * np.exp(self.rng.normal(0, SHARE_EYE_SD, self.n))
        self.cohorts.append(Cohort(day, np.clip(share, 0, 1), 0.0, np.zeros(self.n)))

    def step(self, day: date, tmean: float) -> None:
        ripened_today = np.zeros(self.n)
        dd = max(tmean - BASE_TEMP_C, 0.0)
        for c in self.cohorts:
            c.degree_days += dd
            now = np.maximum(self._ripened(c), c.ripened)
            ripened_today += self.potential() * c.share * self.factor * (now - c.ripened)
            c.ripened = now
        self.cohorts = [c for c in self.cohorts if c.ripened.min() < 0.9999]
        self.pool = np.concatenate([ripened_today[:, None], self.pool[:, :-1]], axis=1)

    # --- the twin's view ---------------------------------------------------------------

    def estimate(self, day: date) -> dict[str, tuple[float, float]]:
        ripe = self.pool[:, :RIPE_DAYS].sum(axis=1)
        over = self.pool[:, RIPE_DAYS:].sum(axis=1)
        green = self.green(day)
        out = {
            "ripe_kg": ripe,
            "overripe_kg": over,
            "hanging_kg": ripe + over,
            "green_kg": green,
            "season_left_kg": green + ripe + over,
        }
        return {k: (float(v.mean()), float(v.std())) for k, v in out.items()}

    # --- corrections -------------------------------------------------------------------

    def _assimilate(self, hx: np.ndarray, y: np.ndarray, r: np.ndarray) -> None:
        """EnKF update of (log factor, log timing, pool) from observations y = h(x) + e."""
        x = np.column_stack([np.log(self.factor), np.log(self.timing), self.pool])  # (n, d)
        hx = hx.reshape(self.n, -1)
        xa, ha = x - x.mean(axis=0), hx - hx.mean(axis=0)
        cxh = xa.T @ ha / (self.n - 1)
        chh = ha.T @ ha / (self.n - 1) + np.diag(r)
        gain = cxh @ np.linalg.inv(chh)
        perturbed = y + self.rng.normal(0, np.sqrt(r), (self.n, len(y)))
        x = x + (perturbed - hx) @ gain.T
        self.factor = np.exp(np.clip(x[:, 0], -3, 1.5))
        self.timing = np.exp(np.clip(x[:, 1], -0.3, 0.3))
        self.pool = np.maximum(x[:, 2:], 0.0)
        # (cohorts keep the share they've ripened: ripening only moves forward)

    def crop_count(self, day: date, est_kg_per_bush: float) -> None:
        left = self.green(day) + self.pool.sum(axis=1)
        if est_kg_per_bush <= 0 or left.max() <= 0:
            return
        y = np.array([np.log(est_kg_per_bush * self.plants)])
        self._assimilate(np.log(np.maximum(left, 1.0)), y, np.array([COUNT_LOG_SD**2]))

    def ripeness(self, day: date, green: int, ripe: int, over: int) -> None:
        n = green + ripe + over
        if n == 0:
            return
        g = self.green(day)
        r, o = self.pool[:, :RIPE_DAYS].sum(axis=1), self.pool[:, RIPE_DAYS:].sum(axis=1)
        tot = np.maximum(g + r + o, 1e-9)
        hx = np.column_stack([r / tot, o / tot])
        y = np.array([ripe / n, over / n])
        p = np.clip(y, 0.02, 0.98)
        self._assimilate(hx, y, p * (1 - p) / SCOUT_EFFECTIVE_N)

    def register(self, bushes: int, picked_kg: float) -> None:
        if bushes <= 0 or picked_kg <= 0:
            return
        hanging = self.pool.sum(axis=1)
        y = np.array([np.log(picked_kg / bushes * self.plants)])
        self._assimilate(np.log(np.maximum(hanging, 1.0)), y, np.array([REGISTER_LOG_SD**2]))


@dataclass
class CropFilter:
    seed: int = 11
    n: int = N_MEMBERS
    units: dict[str, UnitCrop] = field(default_factory=dict)
    day: date | None = None  # the next day to step

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        for b in BLOCKS:
            for v in ("AR", "RB"):
                if b.plantings.get(v):
                    code = f"{b.code}-{v}"
                    self.units[code] = UnitCrop(code, b.plantings[v], self.n, rng)

    def run_day(self, day: date, tmean: dict[str, float], records: dict) -> None:
        """One day: blossoms, physics and picks, then the day's corrections.

        records: {"blossoms": [(unit, pct)], "counts": [(unit, kg/bush)],
                  "ripeness": [(unit, g, r, o)], "register": [(unit, bushes, kg)]}"""
        for code, pct in records.get("blossoms", []):
            self.units[code].blossom(day, pct)
        picked = {code: kg for code, _b, kg in records.get("register", [])}
        reg = {code: b for code, b, _kg in records.get("register", [])}
        for code, u in self.units.items():
            t = tmean.get(u.block)
            u.step(day, normal_tmean(u.block, day) if t is None else t)
            if code in reg:  # what was hanging where the crew picked, then the picks
                u.register(reg[code], picked[code])
                _pick(u, picked[code])
        for code, kg in records.get("counts", []):
            self.units[code].crop_count(day, kg)
        for code, g, r, o in records.get("ripeness", []):
            self.units[code].ripeness(day, g, r, o)
        self.day = day + timedelta(days=1)

    def estimate(self, day: date) -> dict[str, dict]:
        return {code: u.estimate(day) for code, u in self.units.items()}


def _pick(u: UnitCrop, kg: float) -> None:
    """The weighed picks: pickers strip every age of the pool by the same fraction."""
    total = u.pool.sum(axis=1)
    frac = np.minimum(kg / np.maximum(total, 1e-9), 1.0)
    u.pool = u.pool * (1 - frac[:, None])
