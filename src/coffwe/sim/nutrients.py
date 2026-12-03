"""Soil fertility: nitrogen, phosphorus, potassium and pH per block -- and the fertilizer
calendar that keeps them up.

Per block, plant-available pools in kg per hectare of cultivated land:

    + mineralisation  shade-tree leaf litter and the dadap's nitrogen fixing feed the soil
    + fertilizer      each product releases its nutrients over days to months
    - uptake          the coffee and its intercrops; most in the monsoon flush, least in
                      the dry season
    - leaching        monsoon drainage washes nitrogen (and some potassium) below the roots
    pH                slowly acidifies (laterite + rain + nitrogen fertilizer); dolomite
                      lime raises it

A block is fed well while every pool is above its sufficiency level; then it yields
exactly what the coffee model says. Below it, the shortfall costs crop (new flowers set
less fruit), plant vigour, and -- for potassium -- resistance to leaf rust. Soil below
pH 5 locks up phosphorus and stunts roots.

The estate's default calendar (organic-leaning, as the estate concept says: compost
and slurry from its own organic loop, rock phosphate, potash, neem cake, dolomite) keeps
every block sufficient, so an estate run on the defaults grows exactly the crop it did
before this model existed. The manager follows the calendar; you can change it.

Soil tests: the lab measures each block's pools with realistic error (about +-10%, pH
+-0.1) -- that, not the true pools, is what the estate (and the twin) knows.
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from coffwe.estate_data import BLOCKS

ACRE_HA = 0.404686

# kg of N, P, K (elemental) per kg of product; days to release; pH change per t/ha
PRODUCTS: dict[str, dict] = {
    "VERMICOMPOST": {"name": "Vermicompost", "N": 0.015, "P": 0.0035, "K": 0.0083, "days": 90},
    "BIOSLURRY": {"name": "Biogas slurry", "N": 0.0012, "P": 0.0004, "K": 0.0008, "days": 20},
    "NEEM-CAKE": {"name": "Neem cake", "N": 0.05, "P": 0.0044, "K": 0.012, "days": 45},
    "ROCK-PHOS": {"name": "Rock phosphate", "N": 0.0, "P": 0.088, "K": 0.0, "days": 180, "ph": 0.2},
    "MOP": {"name": "Muriate of potash", "N": 0.0, "P": 0.0, "K": 0.50, "days": 10},
    "NPK-LEGACY": {
        "name": "NPK 17:17:17",
        "N": 0.17,
        "P": 0.075,
        "K": 0.141,
        "days": 15,
        "ph": -0.2,
    },
    "DOLOMITE": {"name": "Dolomite lime", "N": 0.0, "P": 0.0, "K": 0.0, "days": 120, "ph": 0.25},
}

START = {"N": 120.0, "P": 30.0, "K": 150.0, "pH": 5.6}
SUFFICIENT = {"N": 80.0, "P": 15.0, "K": 100.0}
MINERALISATION_PER_YEAR = {"N": 130.0, "P": 3.0, "K": 20.0}
UPTAKE_PER_YEAR = {"N": 110.0, "P": 12.0, "K": 120.0}
LEACH_PER_MM = {"N": 0.0003, "P": 0.0, "K": 0.00008}  # share of the pool per mm drained
ACIDIFICATION_PER_YEAR = 0.08
PH_LOCKUP = 5.0  # below this, phosphorus is locked up and roots suffer

# The default calendar: (month, day, product, kg per hectare, every N years)
DEFAULT_CALENDAR: list[dict] = [
    {
        "month": 4,
        "day": 10,
        "product": "DOLOMITE",
        "kg_per_ha": 1000,
        "every_years": 2,
        "why": "correct soil acidity before the monsoon",
    },
    {
        "month": 5,
        "day": 20,
        "product": "ROCK-PHOS",
        "kg_per_ha": 150,
        "every_years": 1,
        "why": "pre-monsoon phosphorus, released slowly through the growing season",
    },
    {
        "month": 5,
        "day": 20,
        "product": "MOP",
        "kg_per_ha": 100,
        "every_years": 1,
        "why": "pre-monsoon potash: berry fill and rust resistance",
    },
    {
        "month": 9,
        "day": 25,
        "product": "NEEM-CAKE",
        "kg_per_ha": 200,
        "every_years": 1,
        "why": "post-monsoon nitrogen, slow release, nematode suppression",
    },
    {
        "month": 9,
        "day": 25,
        "product": "MOP",
        "kg_per_ha": 100,
        "every_years": 1,
        "why": "post-monsoon potash for the ripening crop",
    },
]


def season_factor(day: date) -> float:
    """Uptake through the year: the monsoon flush, fruit filling, the dry rest."""
    if 6 <= day.month <= 10:
        return 1.5
    if day.month in (11, 12, 1):
        return 1.0
    return 0.5


@dataclass
class NutrientModel:
    pools: dict[str, np.ndarray] = field(default_factory=dict)
    pending: list[tuple[int, str, float, int]] = field(
        default_factory=list
    )  # (block, nut, kg/ha/day, days left)
    log: list[dict] = field(default_factory=list)  # every application
    tests: list[dict] = field(default_factory=list)  # every soil test

    def __post_init__(self) -> None:
        n = len(BLOCKS)
        if not self.pools:
            self.pools = {k: np.full(n, v) for k, v in START.items()}
        self.ha = np.array([float(b.area_acres - b.buffer_acres) * ACRE_HA for b in BLOCKS])

    # --- daily ----------------------------------------------------------------------

    def step(self, day: date, drainage_mm: np.ndarray) -> None:
        p = self.pools
        sf = season_factor(day)
        for nut in ("N", "P", "K"):
            p[nut] = (
                p[nut]
                + MINERALISATION_PER_YEAR[nut] / 365
                - UPTAKE_PER_YEAR[nut] / 365 * sf * self.sufficiency_of(nut)
                - p[nut] * LEACH_PER_MM[nut] * drainage_mm
            )
        p["pH"] = p["pH"] - ACIDIFICATION_PER_YEAR / 365
        still = []
        for b, nut, per_day, left in self.pending:  # fertilizer still releasing
            if nut == "pH":
                p["pH"][b] += per_day
            else:
                p[nut][b] += per_day
            if left > 1:
                still.append((b, nut, per_day, left - 1))
        self.pending = still
        for k in p:
            p[k] = np.maximum(p[k], 0.0)

    def apply(self, day: date, block_index: int, product: str, kg_per_ha: float, why: str) -> float:
        """Spread a product on a block; its nutrients release over the following days.
        Returns the kg used (for the stores ledger)."""
        spec = PRODUCTS[product]
        days = spec["days"]
        for nut in ("N", "P", "K"):
            if spec[nut]:
                self.pending.append((block_index, nut, kg_per_ha * spec[nut] / days, days))
        if spec.get("ph"):
            self.pending.append((block_index, "pH", kg_per_ha / 1000 * spec["ph"] / days, days))
        kg = kg_per_ha * self.ha[block_index]
        self.log.append(
            {
                "day": day,
                "block_code": BLOCKS[block_index].code,
                "product": product,
                "kg_per_ha": kg_per_ha,
                "kg": round(kg, 1),
                "why": why,
            }
        )
        return kg

    # --- what it does to the crop ------------------------------------------------------

    def sufficiency_of(self, nut: str) -> np.ndarray:
        level = self.pools[nut]
        if nut == "P":  # acid soil locks phosphorus up
            level = level * np.where(self.pools["pH"] < PH_LOCKUP, 0.7, 1.0)
        return np.minimum(level / SUFFICIENT[nut], 1.0)

    def sufficiency(self) -> np.ndarray:
        """Per block, 0..1: the most limiting nutrient (Liebig's law of the minimum)."""
        s = np.minimum.reduce([self.sufficiency_of(n) for n in ("N", "P", "K")])
        return s * np.where(self.pools["pH"] < PH_LOCKUP, 0.9, 1.0)

    # --- the lab ------------------------------------------------------------------------

    def soil_test(self, day: date, block_index: int, rng: np.random.Generator, by: str) -> dict:
        p = self.pools
        t = {
            "day": day,
            "block_code": BLOCKS[block_index].code,
            "by": by,
            "n_kg_ha": round(float(p["N"][block_index] * rng.lognormal(0, 0.1)), 1),
            "p_kg_ha": round(float(p["P"][block_index] * rng.lognormal(0, 0.1)), 1),
            "k_kg_ha": round(float(p["K"][block_index] * rng.lognormal(0, 0.1)), 1),
            "ph": round(float(p["pH"][block_index] + rng.normal(0, 0.1)), 2),
        }
        self.tests.append(t)
        return t

    def snapshot(self, day: date) -> list[dict]:
        p = self.pools
        return [
            {
                "day": day,
                "block_code": b.code,
                "n_kg_ha": round(float(p["N"][i]), 2),
                "p_kg_ha": round(float(p["P"][i]), 2),
                "k_kg_ha": round(float(p["K"][i]), 2),
                "ph": round(float(p["pH"][i]), 3),
                "sufficiency": round(float(self.sufficiency()[i]), 3),
            }
            for i, b in enumerate(BLOCKS)
        ]


def due_entries(calendar: list[dict], day: date, first_year: int) -> list[dict]:
    """Calendar entries whose date is today (and whose every-N-years cycle falls this year)."""
    out = []
    for e in calendar:
        if (day.month, day.day) == (e["month"], e["day"]):
            every = int(e.get("every_years", 1))
            if (day.year - first_year) % every == 0:
                out.append(e)
    return out


def tomorrow(day: date) -> date:
    return day + timedelta(days=1)
