"""Baseline estate management: the decisions a typical Western Ghats manager makes.

The simulator is the "real estate", but a real estate is also *managed*. Until the AI
brains take over decisions (Phase 5+, acting through the Phase 8 actuators), this
policy plays the estate manager, using standard Karnataka practice:

* Blossom irrigation -- if a block's coffee hasn't blossomed by a set date (rain
  failed), run the sprinklers BLOSSOM_IRRIGATION_MM to force the blossom.
* Backing irrigation -- if a blossom was forced and no meaningful rain follows within
  BACKING_AFTER_DAYS, irrigate once more so the flowers set fruit.
* Picking plan -- each picking day, send the available pickers to the blocks with the
  most ripe (and especially over-ripe) cherry.
* Reordering -- restock consumables that fall below their reorder level.
* Integrated pest management -- monthly pheromone lures; weekly scouting; Beauveria
  against berry borer and Bordeaux against leaf rust only above thresholds; gleaning
  fallen berries once a block's harvest is over.
* Field work and feeding -- weeding (Dec-Jan) and shade lopping (Feb-Mar); vermicompost
  spread on each block once its harvest is over.

Decisions are taken at the start of each day and applied by the soil model as
irrigation over the morning hours (when the sprinkler crew works).
"""

import math
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np

from coffwe.estate_data import BLOCKS, INVENTORY_ITEMS, apportion
from coffwe.sim.coffee import CoffeeModel
from coffwe.sim.harvest import NO_PICKING_RAIN_MM, HarvestModel, InventoryLedger
from coffwe.sim.pests import PestModel

MIN_PICKABLE_KG_PER_PLANT = 0.06  # less than this and a picking round isn't worth it


def harvest_over(coffee: CoffeeModel, unit_code: str) -> bool:
    """The season's picking is done when what's left -- hanging or still to ripen -- is
    under half a worthwhile round per plant. Stragglers are left to the gleaners."""
    u = coffee.unit(unit_code)
    return coffee.season_crop_left_kg(unit_code) / u.plants < MIN_PICKABLE_KG_PER_PLANT / 2


BLOSSOM_IRRIGATION_MM = 30.0
BACKING_IRRIGATION_MM = 25.0
BACKING_AFTER_DAYS = 18
BACKING_RAIN_MM = 10.0  # a natural shower this size makes backing irrigation unnecessary
IRRIGATION_HOURS = range(6, 12)  # 06:00-11:59

# IPM thresholds and doses
SCOUT_SAMPLE = 100  # berries / leaves inspected per block on a scouting round
CBB_THRESHOLD = 0.05  # sampled share of bored berries that triggers Beauveria
BEAUVERIA_KG_PER_ACRE = 0.4
BEAUVERIA_GAP_DAYS = 21
RUST_THRESHOLD = 0.08  # sampled share of rusted leaves...
RUST_RISK_THRESHOLD = 3.0  # ...AND this much infection weather over the last 14 days
BORDEAUX_KG_PER_ACRE = 2.0  # 1% Bordeaux: equal copper sulphate and lime
BORDEAUX_GAP_DAYS = 30
SPRAY_MAX_RAIN_MM = 5.0  # sprays wash off: don't spray on a wet day

WEEDING_HOURS = 6.0  # per brush cutter per weeding day
LOPPING_HOURS = 5.0


@dataclass
class BaselineManagement:
    # Robusta is usually irrigated first (earlier crop, warmer blocks); Arabica later.
    robusta_deadline: tuple[int, int] = (2, 20)
    arabica_deadline: tuple[int, int] = (3, 10)
    log: list[dict] = field(default_factory=list)
    ipm_enabled: bool = True  # False = the "no pest management" counterfactual
    ipm_log: list[dict] = field(default_factory=list)
    _last_spray: dict[str, dict[str, date]] = field(default_factory=dict)
    _fed: dict[str, int] = field(default_factory=dict)  # block -> season fed
    _forced: dict[str, date] = field(default_factory=dict)  # block -> forced blossom date
    _rain_since: dict[str, float] = field(default_factory=dict)

    def _p(self, key: str, default):
        """The policy in force (set each morning by the estate), else the old constant."""
        pol = getattr(self, "pol", None)
        return default if pol is None else pol.get(key, default)

    def handed_over(self, area: str) -> bool:
        """Phase 5: is this area's brain on (advise or act)? Then the brain owns the job and
        the baseline stands aside -- only orders (the brain's, or yours) get it done."""
        return self._p(f"brain_{area}", "off") != "off"

    def irrigation_for(self, day: date, coffee: CoffeeModel) -> np.ndarray:
        """mm of irrigation per block (BLOCKS order) to apply today."""
        plan = np.zeros(len(BLOCKS))
        if self.handed_over("water"):
            return plan  # the Water brain decides; its orders arrive as irrigation orders
        for i, b in enumerate(BLOCKS):
            reason = None
            rb_by = self._p("robusta_blossom_by", self.robusta_deadline)
            ar_by = self._p("arabica_blossom_by", self.arabica_deadline)
            due_rb = "RB" in b.plantings and day >= date(day.year, *rb_by)
            due_ar = "AR" in b.plantings and day >= date(day.year, *ar_by)
            if day.month <= 4 and (
                (due_rb and coffee.unblossomed(b.code, "RB"))
                or (due_ar and coffee.unblossomed(b.code, "AR"))
            ):
                if b.code not in self._forced or self._forced[b.code].year != day.year:
                    plan[i], reason = self._p("blossom_mm", BLOSSOM_IRRIGATION_MM), "blossom"
                    self._forced[b.code] = day
                    self._rain_since[b.code] = 0.0
            elif (
                b.code in self._forced
                and self._forced[b.code].year == day.year
                and day
                == self._forced[b.code]
                + timedelta(days=self._p("backing_after_days", BACKING_AFTER_DAYS))
                and self._rain_since.get(b.code, 0.0) < BACKING_RAIN_MM
            ):
                plan[i], reason = self._p("backing_mm", BACKING_IRRIGATION_MM), "backing"
            if reason:
                self.log.append(
                    {"date": day, "block_code": b.code, "mm": plan[i], "reason": reason}
                )
        return plan

    def observe_rain(self, rain_mm: np.ndarray) -> None:
        """End-of-day: remember natural rain since each forced blossom."""
        for i, b in enumerate(BLOCKS):
            if b.code in self._rain_since:
                self._rain_since[b.code] += float(rain_mm[i])

    @staticmethod
    def hourly(plan_mm: np.ndarray, hour: int) -> np.ndarray:
        if hour in IRRIGATION_HOURS:
            return plan_mm / len(IRRIGATION_HOURS)
        return np.zeros_like(plan_mm)

    # --- harvest -----------------------------------------------------------------

    def plan_picking(
        self,
        day: date,
        coffee: CoffeeModel,
        harvest: HarvestModel,
        rain_mm: float,
        forced: dict[str, int] | None = None,
    ) -> dict[str, list[str]]:
        """Send today's pickers where the ripe crop is.

        A unit is worth a round once it holds MIN_PICKABLE_KG_PER_PLANT of red or
        over-ripe cherry. Each such unit "needs" enough pickers to clear it today;
        if there aren't enough pickers, they're shared out in proportion to need
        (largest-remainder, so every picker is placed). Over-ripe cherry counts
        double -- it falls soon, so it's the most urgent.
        """
        if rain_mm > self._p("picking_rain_cutoff_mm", NO_PICKING_RAIN_MM):
            return {}
        pickers = harvest.available_pickers(day)
        cap = self._p("max_pickers", None)
        if cap is not None:
            pickers = pickers[:cap]
        if not pickers:
            return {}
        out: dict[str, list[str]] = {}
        # Your orders first: N pickers to a block, shared between its varieties by ripe crop.
        for block, n in (forced or {}).items():
            units = [u for u in coffee.units if u.block.code == block]
            ripe = {u.code: u.ripe_kg + 2 * u.overripe_kg for u in units}
            if not units or not pickers:
                continue
            n = min(n, len(pickers))
            share = (
                apportion(n, {k: max(v, 1e-6) for k, v in ripe.items()})
                if len(units) > 1
                else {units[0].code: n}
            )
            for code, k in share.items():
                out[code], pickers = out.get(code, []) + pickers[:k], pickers[k:]
        if self.handed_over("harvest"):
            return out  # the Harvest brain decides: only the crews ordered go out
        threshold = self._p("ripe_threshold_kg_per_plant", MIN_PICKABLE_KG_PER_PLANT)
        priority = self._p("block_priority", {})
        need: dict[str, int] = {}
        for u in coffee.units:
            if u.code in out:
                continue
            plants = harvest.plants[u.code]
            if (u.ripe_kg + u.overripe_kg) / plants < threshold:
                continue
            urgent_kg = u.ripe_kg + 2 * u.overripe_kg
            weight = float(priority.get(u.block.code, 1)) if priority else 1
            need[u.code] = max(
                1, math.ceil(weight * urgent_kg / harvest.expected_rate(u.code, coffee))
            )
        if not need or not pickers:
            return out
        if sum(need.values()) > len(pickers):
            need = {k: v for k, v in apportion(len(pickers), need).items() if v}
        order = iter(pickers)
        return out | {code: [next(order) for _ in range(n)] for code, n in need.items()}

    # --- inventory ---------------------------------------------------------------

    def reorder(self, day: date, ledger: InventoryLedger, from_day: date) -> None:
        """Top any item that fell below its reorder level back up to its opening stock."""
        if day < from_day:
            return
        for item in INVENTORY_ITEMS:
            if item.reorder_level is None:
                continue
            on_hand = ledger.on_hand[item.code]
            if on_hand < float(item.reorder_level):
                ledger.record(day, item.code, float(item.opening_balance) - on_hand, "purchase",
                              notes="reorder: below reorder level")  # fmt: skip

    # --- integrated pest management (monitor -> analyse -> intervene) --------------

    def ipm(
        self,
        day: date,
        coffee: CoffeeModel,
        pests: PestModel,
        ledger: InventoryLedger,
        ledger_from: date,
        rain_mm: float,
        rng: np.random.Generator,
    ) -> None:
        """Organic pest management, following the estate concept's IPM table.

        Scouting is *sampling*: the keeper inspects SCOUT_SAMPLE berries or leaves per
        block, so decisions rest on a noisy estimate, never on the true infestation.
        """
        if not self.ipm_enabled or not self._p("ipm", True):
            pests.trapping = False
            return
        pests.trapping = True

        def use(item: str, qty: float, block: str | None, note: str) -> None:
            if day < ledger_from or qty <= 0:
                return
            # A planned job: buy the shortfall (plus the usual buffer) *before* starting.
            if ledger.on_hand[item] < qty:
                buffer = float(
                    next(i for i in INVENTORY_ITEMS if i.code == item).reorder_level or 0
                )
                ledger.record(day, item, qty - ledger.on_hand[item] + buffer, "purchase",
                              notes=f"bought ahead of: {note}")  # fmt: skip
            ledger.record(day, item, -qty, "used", block_code=block, notes=note)

        if day.day == 1:  # fresh pheromone lures in every trap, monthly
            use("CBB-LURE", sum(pests.traps.values()), None, "monthly lure replacement")

        if self.handed_over("pest"):
            return  # the Pest brain decides sprays and gleaning (the lures above stay routine)
        sprayable = rain_mm < SPRAY_MAX_RAIN_MM
        is_scouting_day = day.weekday() == 5
        for b in BLOCKS:
            units = pests.block_units(b.code)
            acres = float(b.area_acres - b.buffer_acres)
            last = self._last_spray.setdefault(b.code, {})

            # Berry borer: Beauveria when sampled infestation crosses the threshold and
            # there are host berries for the beetles to be in.
            if is_scouting_day and sprayable:
                bored = max(rng.binomial(SCOUT_SAMPLE, p.infestation) for p in units) / SCOUT_SAMPLE
                hosts = sum(coffee.susceptible_kg(p.code) for p in units)
                gap = self._p("beauveria_gap_days", BEAUVERIA_GAP_DAYS)
                due = day - last.get("beauveria", date.min) >= timedelta(days=gap)
                if bored >= self._p("borer_threshold", CBB_THRESHOLD) and hosts > 0 and due:
                    pests.spray_beauveria(b.code, day)
                    last["beauveria"] = day
                    kg = BEAUVERIA_KG_PER_ACRE * acres
                    use("BEAUVERIA", kg, b.code, f"Beauveria spray, scouted {bored:.0%} bored")
                    self.ipm_log.append({"day": day, "block_code": b.code, "action": "beauveria",
                                         "scouted": bored})  # fmt: skip

            # Leaf rust: Bordeaux only above the risk threshold (not on a calendar).
            arabica = [p for p in units if p.variety == "AR"]
            if is_scouting_day and sprayable and arabica:
                p = arabica[0]
                rusted = rng.binomial(SCOUT_SAMPLE, p.rust_incidence) / SCOUT_SAMPLE
                gap = self._p("bordeaux_gap_days", BORDEAUX_GAP_DAYS)
                due = day - last.get("bordeaux", date.min) >= timedelta(days=gap)
                risky = p.rust_risk() >= self._p("rust_risk_threshold", RUST_RISK_THRESHOLD)
                if rusted >= self._p("rust_threshold", RUST_THRESHOLD) and risky and due:
                    pests.spray_bordeaux(b.code)
                    last["bordeaux"] = day
                    for item in ("CU-SULPHATE", "LIME"):
                        use(item, BORDEAUX_KG_PER_ACRE * acres, b.code,
                            f"1% Bordeaux, scouted {rusted:.0%} rusted")  # fmt: skip
                    self.ipm_log.append({"day": day, "block_code": b.code, "action": "bordeaux",
                                         "scouted": rusted})  # fmt: skip

            # Field hygiene: once a block's harvest is over, collect the fallen berries.
            season = day.year if day.month <= 6 else day.year + 1
            done = all(harvest_over(coffee, p.code) for p in units)
            gleaning = self._p("gleaning", True)
            if gleaning and 2 <= day.month <= 5 and done and units[0].gleaned_season != season:
                pests.glean(b.code, season)
                self.ipm_log.append({"day": day, "block_code": b.code, "action": "gleaning",
                                     "scouted": None})  # fmt: skip

    # --- field operations & feeding the soil ---------------------------------------

    @staticmethod
    def field_operations(day: date) -> dict[str, float]:
        """Machine hours for routine field work today: post-monsoon weeding with the
        brush cutters (Dec-Jan, Tue/Thu) and shade lopping with the chainsaw (Feb-Mar,
        Wednesdays) -- opening the canopy before the blossom."""
        hours: dict[str, float] = {}
        if day.month in (12, 1) and day.weekday() in (1, 3):
            hours |= {"BRUSH-01": WEEDING_HOURS, "BRUSH-02": WEEDING_HOURS}
        if day.month in (2, 3) and day.weekday() == 2:
            hours["CHAINSAW-01"] = LOPPING_HOURS
        return hours

    def feed_blocks(self, day: date, coffee: CoffeeModel, organics) -> None:
        """Once a block's harvest is over (Feb-May), spread vermicompost on it, once a season."""
        if not 2 <= day.month <= 5:
            return
        season = day.year
        for b in BLOCKS:
            units = [u for u in coffee.units if u.block.code == b.code]
            done = all(harvest_over(coffee, u.code) for u in units)
            if done and self._fed.get(b.code) != season:
                # Only counts as fed if there was compost to spread; otherwise try again
                # tomorrow, after the stores have restocked.
                if organics.apply_vermicompost(day, b.code, sum(u.plants for u in units)) > 0:
                    self._fed[b.code] = season
