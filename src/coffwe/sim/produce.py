"""The estate's other produce, and its stores (Phase 4 M5c): black pepper, areca nut, honey.

Pepper (8,690 vines on the shade trees, B1-B9)
  A healthy mature vine gives ~1.8 kg of green berries a year, ~0.6 kg once dried to black
  pepper (a third of the weight survives drying). Spikes ripen unevenly, so the field gang
  harvests each block in two rounds between late December and February (60% then 40%),
  climbing ladders, Monday to Saturday, not in heavy rain. A vine's crop scales with its
  vigour; vines with quick wilt bear little, dead ones nothing. Each day's picking from a
  block is a lot: threshed the same day, sun-dried on the yard (5 good drying days; rain
  stops it -- the yard is open), stored dry, dispatched with the 1st/15th lorry once at
  least 200 kg is waiting.

Areca (1,360 palms, mostly B3)
  ~3 kg of dry nut a palm a year, harvested in three rounds of bunches by climbers between
  mid-November and mid-February. Fruit rot (koleroga) in the monsoon costs part of the crop.
  Ripe nuts are dried whole in the sun for "chali" -- about 45 good drying days -- then
  stored and dispatched like pepper (at least 300 kg).

Honey
  Each hive harvest (the bee model) becomes a lot of jarred honey in the store; sold with
  the lorry once 20 kg is waiting.

Every lot is a record with its stage -- harvested -> drying -> stored -> dispatched -- and
where it is (the drying yard or the store). Coffee keeps its own batches (harvest.py), with
the same stages. Draws from its own random stream: adding produce changes nothing else.
"""

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from coffwe.sim.harvest import (
    CLOUDY_DAY_CREDIT,
    DISPATCH_DAYS_OF_MONTH,
    DRY_DAY_CREDIT,
    GOOD_DRYING_SOLAR_WM2,
)
from coffwe.sim.rng import stream

PEPPER_DRY_KG_PER_VINE, PEPPER_DRY_RECOVERY = 0.6, 1 / 3
PEPPER_ROUNDS = (((12, 20), 0.6), ((1, 25), 0.4))  # (start month, day), share of the crop
PEPPER_VINES_PER_DAY = 300  # the field gang on ladders
PEPPER_DRYING_DAYS, PEPPER_DISPATCH_KG = 5.0, 200.0
ARECA_DRY_KG_PER_PALM, ARECA_DRY_RECOVERY = 3.0, 0.35
ARECA_ROUNDS = (((11, 15), 0.35), ((12, 20), 0.35), ((1, 25), 0.30))
ARECA_PALMS_PER_DAY = 120  # two climbers
ARECA_DRYING_DAYS, ARECA_DISPATCH_KG = 45.0, 300.0
HONEY_DISPATCH_KG = 20.0
NO_HARVEST_RAIN_MM = 10.0


@dataclass
class Lot:
    code: str
    product: str  # pepper / areca / honey
    source: str  # block code or hive code
    harvested_on: date
    fresh_kg: float
    stage: str = "harvested"  # harvested -> drying -> stored -> dispatched
    stage_since: date | None = None
    drying_credit: float = 0.0
    dry_kg: float | None = None
    site: str = "DRY"  # the drying yard, then the store
    dispatched_on: date | None = None


@dataclass
class Produce:
    seed: int
    rng: np.random.Generator = field(init=False)
    lots: list[Lot] = field(default_factory=list)
    todo: dict = field(default_factory=dict)  # (product, round) -> plant indices still to pick
    _honey_seen: int = 0

    def __post_init__(self) -> None:
        self.rng = stream(self.seed, "produce")

    def on_day(
        self, day: date, plants, bee_harvests: list[dict], rain_mm: float, solar_wm2: float
    ) -> None:
        if day.weekday() != 6 and rain_mm < NO_HARVEST_RAIN_MM:
            self._harvest(
                day,
                plants,
                "pepper",
                plants.pepper_idx,
                PEPPER_ROUNDS,
                PEPPER_VINES_PER_DAY,
                PEPPER_DRY_KG_PER_VINE / PEPPER_DRY_RECOVERY,
            )
            self._harvest(
                day,
                plants,
                "areca",
                plants.areca_idx,
                ARECA_ROUNDS,
                ARECA_PALMS_PER_DAY,
                ARECA_DRY_KG_PER_PALM / ARECA_DRY_RECOVERY,
            )
        for h in bee_harvests[self._honey_seen :]:
            self.lots.append(
                Lot(
                    f"HN-{h['day']:%y%m%d}-{h['hive_code']}",
                    "honey",
                    h["hive_code"],
                    h["day"],
                    h["honey_kg"],
                    "stored",
                    h["day"],
                    dry_kg=h["honey_kg"],
                    site="STORE",
                )
            )
        self._honey_seen = len(bee_harvests)
        self._process(day, rain_mm, solar_wm2)

    # --- harvest -------------------------------------------------------------------------

    def _harvest(self, day, plants, product, idx, rounds, per_day, fresh_per_plant) -> None:
        for k, ((m, d), share) in enumerate(rounds):
            start = date(day.year, m, d)
            if m >= 10 and day.month < 6:  # a round that started last calendar year
                start = date(day.year - 1, m, d)
            if not (start <= day and (day - start).days < 50):
                continue
            key = (product, start.year, k)
            if key not in self.todo:  # this round's list: every living plant, block by block
                order = np.argsort(plants.block[idx], kind="stable")
                self.todo[key] = list(idx[order])
            todo = self.todo[key]
            if not todo:
                continue
            take, self.todo[key] = todo[:per_day], todo[per_day:]
            take = np.array(take)
            take = take[plants.alive[take]]
            if not len(take):
                continue
            health = plants.vigour[take].clip(0.3, 1.6)
            if product == "pepper":
                health = health * np.where(plants.wilt_days[take] > 0, 0.2, 1.0)
            else:
                health = health * (1 - plants.koleroga[take].clip(0, 1))
            kg = fresh_per_plant * share * health * self.rng.lognormal(0, 0.15, len(take))
            for block in np.unique(plants.block[take]):
                sel = plants.block[take] == block
                fresh = float(kg[sel].sum())
                if fresh < 0.5:
                    continue
                code = f"{'PP' if product == 'pepper' else 'AN'}{k + 1}-{day:%y%m%d}-{block}"
                # (rounds overlap: the round number keeps a block's two lots on a day apart)
                self.lots.append(
                    Lot(code, product, str(block), day, round(fresh, 1), "harvested", day)
                )

    # --- drying, storing, dispatch ---------------------------------------------------------

    def _process(self, day, rain_mm, solar_wm2) -> None:
        credit = (
            0.0
            if rain_mm >= 2.0  # (the open yard: rain stops drying)
            else DRY_DAY_CREDIT
            if solar_wm2 >= GOOD_DRYING_SOLAR_WM2
            else CLOUDY_DAY_CREDIT
        )
        for lot in self.lots:
            if lot.stage == "harvested" and lot.product != "honey":
                lot.stage, lot.stage_since = "drying", day  # (pepper threshed the same day)
            elif lot.stage == "drying":
                lot.drying_credit += credit
                need, recovery = (
                    (PEPPER_DRYING_DAYS, PEPPER_DRY_RECOVERY)
                    if lot.product == "pepper"
                    else (ARECA_DRYING_DAYS, ARECA_DRY_RECOVERY)
                )
                if lot.drying_credit >= need:
                    lot.stage, lot.stage_since, lot.site = "stored", day, "STORE"
                    lot.dry_kg = round(lot.fresh_kg * recovery, 1)
        if day.day in DISPATCH_DAYS_OF_MONTH:
            for product, least in (
                ("pepper", PEPPER_DISPATCH_KG),
                ("areca", ARECA_DISPATCH_KG),
                ("honey", HONEY_DISPATCH_KG),
            ):
                ready = [x for x in self.lots if x.product == product and x.stage == "stored"]
                if sum(x.dry_kg or 0 for x in ready) >= least:
                    for x in ready:
                        x.stage, x.stage_since, x.dispatched_on, x.site = (
                            "dispatched",
                            day,
                            day,
                            None,
                        )

    def rows(self) -> list[dict]:
        return [
            {
                "day": x.harvested_on,
                "code": x.code,
                "product": x.product,
                "source": x.source,
                "fresh_kg": x.fresh_kg,
                "dry_kg": x.dry_kg,
                "stage": x.stage,
                "stage_since": x.stage_since,
                "site": x.site,
                "dispatched_on": x.dispatched_on,
            }
            for x in self.lots
        ]
