"""The estate's crop records: what the manager, scouts and supervisors write down about
the coffee -- each with the errors people make. The twin estimates the crop from these.

  blossom diary      the day flowers opened in each block, and the manager's eyeball
                     estimate of how much of the bud load opened ("about 60% blossom")
  crop count         mid-October, before the harvest: berries counted on 20 sample bushes
                     per block (Coffee Board practice), turned into kg per bush with the
                     standard berry weight -- sampling error, plus berries that are
                     heavier or lighter than standard this year
  ripeness scouting  weekly through the harvest: 30 berries on each of 10 sample bushes
                     sorted green / ripe / over-ripe (bushes differ: some were picked)
  picking register   each picking day: how many bushes the crew covered in the block
                     (the supervisor's tally of rows, so roughly)

Everything here draws from its own random stream, so keeping these records doesn't
change anything else the simulator does.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from coffwe.sim.coffee import CURRENT_SEASON_MIN_AGE_DAYS, CoffeeModel
from coffwe.sim.rng import stream

BERRY_G = 1.7  # standard fresh-cherry berry weight (g) the scouts convert with
BERRY_G_YEAR_SD = 0.10  # this year's berries are heavier/lighter than standard
COUNT_DAY = (10, 15)
COUNT_BUSHES, BUSH_CV = 20, 0.45  # bushes differ a lot in how many berries they carry
SCOUT_WEEKDAY = 0  # Monday
SCOUT_MONTHS = (10, 11, 12, 1, 2, 3)
SCOUT_BUSHES, SCOUT_BERRIES, BUSH_CONCENTRATION = 10, 30, 20.0
BLOSSOM_EYE_SD = 0.15  # the manager's estimate of the share of buds that opened (log sd)
TALLY_SD = 0.06  # the supervisor's count of bushes covered (relative)


@dataclass
class CropRecords:
    seed: int
    rng: np.random.Generator = field(init=False)
    blossoms: list[dict] = field(default_factory=list)
    counts: list[dict] = field(default_factory=list)
    ripeness: list[dict] = field(default_factory=list)
    register: list[dict] = field(default_factory=list)
    weather: list[dict] = field(default_factory=list)  # the daily weather register
    _blossoms_seen: int = 0
    _berry_g: dict = field(default_factory=dict)  # (unit, season year) -> true berry weight

    def __post_init__(self) -> None:
        self.rng = stream(self.seed, "crop-records")

    def weather_day(self, day: date, hours: list[dict]) -> None:
        """The estate's weather register: the mast's rain gauge and its min/max thermometer,
        read each morning (to 0.1 mm and 0.5 degC). Its own random stream."""
        if getattr(self, "wx_rng", None) is None:
            self.wx_rng = stream(self.seed, "weather-register")
        t = np.array([h["air_temperature"] for h in hours])
        noise = self.wx_rng.normal(0, 0.2, 3)
        self.weather.append(
            {
                "day": day,
                "rain_mm": round(float(sum(h["rainfall"] for h in hours)), 1),
                "tmin_c": round(2 * float(t.min() + noise[0])) / 2,
                "tmax_c": round(2 * float(t.max() + noise[1])) / 2,
                "tmean_c": round(float(t.mean() + noise[2]), 1),
            }
        )

    def on_day(
        self, day: date, coffee: CoffeeModel, harvest_rows: list[dict], agents=None, plants=None
    ) -> None:
        self._diary(coffee)
        if (day.month, day.day) == COUNT_DAY:
            self._count(day, coffee)
        if day.weekday() == SCOUT_WEEKDAY and day.month in SCOUT_MONTHS:
            self._scout(day, coffee)
        self._register(day, coffee, harvest_rows, agents, plants)

    # --- the four records ------------------------------------------------------------

    def _diary(self, coffee: CoffeeModel) -> None:
        for b in coffee.blossom_log[self._blossoms_seen :]:
            eye = b["flowers_share"] * self.rng.lognormal(0, BLOSSOM_EYE_SD)
            self.blossoms.append(
                {
                    "day": b["opened_on"],
                    "block_code": b["block_code"],
                    "variety": b["variety"],
                    "shower_mm": round(b["trigger_mm"]),
                    "opened_pct": int(5 * round(min(eye, 1) * 20)),
                }
            )
        self._blossoms_seen = len(coffee.blossom_log)

    def _count(self, day: date, coffee: CoffeeModel) -> None:
        for u in coffee.units:
            kg = coffee.season_crop_left_kg(u.code)
            if kg <= 0:
                continue
            g = self._berry_g.setdefault(
                (u.code, day.year), BERRY_G * float(self.rng.lognormal(0, BERRY_G_YEAR_SD))
            )
            berries = kg / u.plants * 1000 / g  # true mean berries per bush
            sample = berries * self.rng.lognormal(-(BUSH_CV**2) / 2, BUSH_CV, COUNT_BUSHES)
            mean = float(np.round(sample).mean())
            self.counts.append(
                {
                    "day": day,
                    "block_code": u.block.code,
                    "variety": u.variety,
                    "bushes": COUNT_BUSHES,
                    "berries_per_bush": round(mean, 1),
                    "est_kg_per_bush": round(mean * BERRY_G / 1000, 3),
                }
            )

    def _scout(self, day: date, coffee: CoffeeModel) -> None:
        for u in coffee.units:
            green = sum(
                c.final_kg() * (1 - c.ripened_share)
                for c in u.cohorts
                if c.days_since_open >= CURRENT_SEASON_MIN_AGE_DAYS
            )
            ripe, over = u.ripe_kg, u.overripe_kg
            total = green + ripe + over
            if total < 0.05 * u.plants * 0.01:  # (practically nothing left on the bushes)
                continue
            p = np.array([green, ripe, over]) / total
            counts = np.zeros(3, dtype=int)
            for _ in range(SCOUT_BUSHES):
                bush = self.rng.dirichlet(BUSH_CONCENTRATION * p + 1e-3)
                counts += self.rng.multinomial(SCOUT_BERRIES, bush)
            self.ripeness.append(
                {
                    "day": day,
                    "block_code": u.block.code,
                    "variety": u.variety,
                    "green": int(counts[0]),
                    "ripe": int(counts[1]),
                    "overripe": int(counts[2]),
                }
            )

    def _register(self, day, coffee, harvest_rows, agents, plants) -> None:
        for r in harvest_rows:
            picked = float(r.get("picked_kg", 0))
            if picked <= 0:
                continue
            code = f"{r['block_code']}-{r['variety']}"
            u = coffee.unit(code)
            if agents is not None and plants is not None and code in plants.units:
                idx = plants.units[code]
                on = agents.picked_on
                n = sum(1 for j in idx if on.get(int(j)) == day)
                covered = n * u.plants / max(len(idx), 1)
            else:  # crews strip whole bushes: the share of the hanging crop they took
                left = float(u.pool.sum())
                covered = u.plants * picked / (picked + left) if picked + left > 0 else 0.0
            tally = covered * self.rng.lognormal(0, TALLY_SD)
            self.register.append(
                {
                    "day": day,
                    "block_code": r["block_code"],
                    "variety": r["variety"],
                    "bushes_covered": int(round(tally)),
                    "picked_kg": round(picked, 2),
                }
            )
