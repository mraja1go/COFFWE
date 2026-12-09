"""The regional weather forecast the estate receives (Phase 4 M6): an IMD-style district
forecast for the next 1-7 days, issued every evening.

A real estate doesn't forecast its own weather; it gets a regional forecast and learns how
far to trust it. This one is made from the simulator's *actual* coming weather at the
estate mast, then spoiled the way regional forecasts are:

  a hillside bias   the forecast is for the district grid cell, whose average ground is
                    ~350 m lower than the estate: it runs ~2 degC warm, and misses part of
                    the orographic rain (only ~75% of the hill's rain)
  errors that grow  temperature off by ~0.8 degC tomorrow, ~3 degC a week out; rain amounts
  with lead time    off by a log-normal factor that widens with lead; wet days missed and
                    dry days forecast wet more often the further ahead
  one story         humidity and temperatures are wrong *with* the rain: a missed wet day
                    is forecast dry, humid-less and warm, so they can't betray the miss
  probability       a "chance of rain" that's sharp tomorrow and fades towards the season's
                    climatology a week out -- forecasters know their skill fades

Your Nature-panel weather changes aren't foreseen (they're the unexpected). Draws from its
own random stream, so issuing forecasts changes nothing else in the simulation.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from coffwe.sim import climate as C
from coffwe.sim.rng import stream

LEADS = range(1, 8)
TEMP_BIAS_C = 2.0  # the district cell is lower and warmer than the estate's hillside
RAIN_FACTOR = 0.75  # ...and misses some of the orographic rain
TEMP_SD = (0.8, 0.35)  # degC: sd = a + b * lead
RAIN_LOG_SD = (0.4, 0.12)
MISS_WET = (0.08, 0.05)  # chance a wet day (>= 1 mm) is forecast dry
FALSE_WET = (0.04, 0.025)  # chance a dry day is forecast wet
RH_SD = (5.0, 1.5)  # % humidity: sd = a + b * lead
RH_MISS = 15.0  # % humidity the forecast is off by on a day it gets the rain wrong
TMAX_MISS, TMIN_MISS = 2.6, -1.2  # degC: a wet day's max is ~2.6 lower, its min ~1.2 higher
POP_SKILL = 0.92  # how much of tomorrow's chance of rain comes from knowing; decays with lead


def _daily(weather, day: date) -> dict[str, float]:
    hours = [weather.hour(day, h) for h in range(24)]
    t = np.array([w["air_temperature"] for w in hours])
    return {
        "rain_mm": float(sum(w["rainfall"] for w in hours)),
        "tmax_c": float(t.max()),
        "tmin_c": float(t.min()),
        "rh_pct": float(np.mean([w["relative_humidity"] for w in hours])),
        "wind_ms": float(np.mean([w["wind_speed"] for w in hours])),
    }


@dataclass
class RegionalForecast:
    seed: int
    rng: np.random.Generator = field(init=False)
    issued: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.rng = stream(self.seed, "regional-forecast")

    def issue(self, day: date, weather) -> list[dict]:
        """The forecast issued on the evening of `day`, for day+1 .. day+7."""
        out = []
        for lead in LEADS:
            target = day + timedelta(days=lead)
            truth = _daily(weather, target)
            month = target.month - 1
            clim_wet = C.NORMALS.wet_days[month] / C.DAYS_IN_MONTH[month]
            wet = truth["rain_mm"] >= C.WET_DAY_THRESHOLD_MM
            r = self.rng
            sd_t = TEMP_SD[0] + TEMP_SD[1] * lead
            # rain: miss it, invent it, or get the amount roughly right
            if wet and r.random() < MISS_WET[0] + MISS_WET[1] * lead:
                rain = 0.0
            elif not wet and r.random() < FALSE_WET[0] + FALSE_WET[1] * lead:
                rain = float(r.gamma(0.8, 4.0))
            elif wet:
                sd_r = RAIN_LOG_SD[0] + RAIN_LOG_SD[1] * lead
                rain = truth["rain_mm"] * RAIN_FACTOR * float(r.lognormal(-(sd_r**2) / 2, sd_r))
            else:
                rain = 0.0
            # humidity comes from the same forecast model as the rain, so it's wrong in the
            # same way: when the forecast misses a wet day it's too dry, when it invents
            # one it's too humid -- it can't betray the rain the forecast got wrong
            f_wet = rain >= C.WET_DAY_THRESHOLD_MM
            miss = 0.0 if f_wet == wet else (1.0 if f_wet else -1.0)  # +1: invented rain
            rh = truth["rh_pct"] - 4 + miss * RH_MISS + r.normal(0, RH_SD[0] + RH_SD[1] * lead)
            skill = POP_SKILL**lead
            knows = 1.0 if rain >= C.WET_DAY_THRESHOLD_MM else 0.0
            pop = skill * (0.85 * knows + 0.1) + (1 - skill) * clim_wet
            out.append(
                {
                    "issued_on": day,
                    "target_day": target,
                    "lead_days": lead,
                    "rain_mm": round(rain, 1),
                    "rain_chance": round(float(np.clip(pop, 0.02, 0.98)), 2),
                    "tmax_c": round(
                        truth["tmax_c"] + TEMP_BIAS_C - miss * TMAX_MISS + float(r.normal(0, sd_t)),
                        1,
                    ),
                    "tmin_c": round(
                        truth["tmin_c"] + TEMP_BIAS_C - miss * TMIN_MISS + float(r.normal(0, sd_t)),
                        1,
                    ),
                    "rh_pct": round(float(np.clip(rh, 5, 100))),
                    "wind_ms": round(max(0.0, truth["wind_ms"] * float(r.lognormal(0, 0.25))), 1),
                }
            )
        self.issued += out
        return out
