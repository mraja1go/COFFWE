# ruff: noqa: E501  (evidence sentences read better unbroken)
"""Phase 6 M3: the brains' learned versions (see docs/plan-phase-6.md).

Each is its Phase 5 brain with some rules deciding from models trained on the factory's simulated
seasons instead of fixed thresholds on raw signals. The orders, limits, evidence, Inbox and
readiness stay the same; a proposal from a learned rule says so in its evidence. Which version a
brain runs is your setting (brain_<area>_engine: rules / learned).
"""

import math
from datetime import date, timedelta

from coffwe.brains.core import Proposal, rule
from coffwe.brains.harvest import DEFAULT_RATE, OVERRIPE_URGENT, HarvestBrain
from coffwe.brains.herd import CRITICAL, FED_WITHIN_DAYS, RECENT_SERVICE_DAYS, HerdBrain
from coffwe.brains.pest import EARLY_ACTION, RISK_ACT, SPRAY_RAIN_MM, PestBrain
from coffwe.brains.water import WET_FORECAST_MM, WaterBrain, stress_from_available
from coffwe.estate_data import BLOCKS

LEARNED: dict = {}  # brain name -> its learned class (filled in as each is built)


RUST_RISK_ACT = 0.5  # the new rust risk at which Bordeaux goes on (rust likely past 8% in 4 weeks)


class LearnedPestBrain(PestBrain):
    """The Pest brain, deciding the borer from the nowcast and its 28-day risk, and leaf rust
    from the new rust risk (M2) -- in place of thresholds on the raw scouting and traps."""

    title = "Pest brain (learned)"

    @rule
    def beauveria(self, sit) -> list[Proposal]:
        """Beauveria where the borer nowcast is at the action level, or its 28-day risk is high."""
        from coffwe.learn import models
        from coffwe.learn.features import borer_today

        pol = sit.policy
        threshold = float(pol.get("borer_threshold", 0.05))
        gap = int(pol.get("beauveria_gap_days", 21))
        rain = self._rain_tomorrow(sit)
        if rain > SPRAY_RAIN_MM:
            return []
        x = borer_today(sit.c, sit.today)
        now = models.borer_nowcast(x)
        x = x.assign(now=now["mean"], lo=now["q10"], hi=now["q90"], risk=models.borer_risk(x))
        done, act_at = self._sprays(sit), EARLY_ACTION * threshold
        out = []
        for b in BLOCKS:
            units = x[x.block == b.code]
            if not len(units):
                continue
            berries = sum(
                (sit.estimate(f"crop:{u}", "hanging_kg") or (0, 0))[0]
                + (sit.estimate(f"crop:{u}", "green_kg") or (0, 0))[0]
                for u in units.unit
            )
            if berries <= 0:
                continue
            last = max(done.get((b.code, "beauveria"), [date.min]))
            if (sit.tomorrow - last).days < gap:
                continue
            worst = units.loc[units.now.idxmax()]
            risky = units.loc[units.risk.idxmax()]
            if worst.now < act_at and risky.risk < RISK_ACT:
                continue
            if worst.now >= act_at:
                why = (
                    f"the borer nowcast puts {worst.unit} at {worst.now:.1%} of berries bored ({worst.lo:.1%}-{worst.hi:.1%}), "
                    f"past the action level of {act_at:.1%} ({EARLY_ACTION:.0%} of your {threshold:.0%} threshold). "
                    f"It weighs {int(worst.scout_n_28d)} bushes scouted in 4 weeks (last {int(worst.days_since_scouted)}{'+' if worst.days_since_scouted >= 60 else ''} days ago), "
                    f"traps at {worst.trap_last:.0f} beetles a trap, and the weather"
                )
            else:
                why = f"the borer-risk model gives {risky.unit} a {risky.risk:.0%} chance of passing {threshold:.0%} within 4 weeks"
            out.append(
                self._spray(
                    sit,
                    b,
                    "beauveria",
                    "urgent" if worst.now >= 2 * threshold else "act",
                    f"Spray Beauveria on {b.code} tomorrow",
                    f"Berry borer in {b.code} (learned): {why}; {berries:,.0f} kg of berries on the bushes; last Beauveria "
                    f"{'never' if last == date.min else last} (gap {gap} days); tomorrow's rain {rain:.1f} mm.",
                    {
                        "nowcast": round(float(worst.now), 4),
                        "range": [round(float(worst.lo), 4), round(float(worst.hi), 4)],
                        "risk": round(float(risky.risk), 3),
                        "rain_mm": round(rain, 1),
                        "engine": "learned",
                    },
                )
            )
        return out

    @rule
    def bordeaux(self, sit) -> list[Proposal]:
        """Bordeaux on Arabica where the rust risk is high (or scouted rust is past the threshold in infection weather)."""
        from coffwe.learn import models
        from coffwe.learn.features import rust_today

        pol = sit.policy
        threshold, gap = (
            float(pol.get("rust_threshold", 0.08)),
            int(pol.get("bordeaux_gap_days", 30)),
        )
        rain = self._rain_tomorrow(sit)
        if rain > SPRAY_RAIN_MM:
            return []
        x = rust_today(sit.c, sit.today)
        x = x.assign(risk=models.rust_risk(x))
        scout, done = self._scouting(sit), self._sprays(sit)
        weather = {a["entity"] for a in sit.alerts if a["kind"] == "rust weather"}
        out = []
        for r in x.itertuples(index=False):
            b = next(bb for bb in BLOCKS if bb.code == r.block)
            last = max(done.get((b.code, "bordeaux"), [date.min]))
            if (sit.tomorrow - last).days < gap:
                continue
            seen = scout.get((b.code, "AR"), {})
            rust = seen.get("rust") or 0.0
            wet = f"block:{b.code}" in weather
            if r.risk < RUST_RISK_ACT and not (rust >= threshold and wet):
                continue
            why = (
                f"the rust-risk model gives a {r.risk:.0%} chance of passing {threshold:.0%} within 4 weeks, from "
                f"{int(r.person_n_14d + r.rover_n_14d + r.drone_n_14d)} bushes graded in 2 weeks (people, rover, drone) "
                f"and {r.wet_days_14d} wet days"
                if r.risk >= RUST_RISK_ACT
                else f"{rust:.0%} of scouted bushes at grade 2+ (threshold {threshold:.0%}) and a leaf-rust-weather alert"
            )
            out.append(
                self._spray(
                    sit,
                    b,
                    "bordeaux",
                    "urgent" if rust >= 2 * threshold else "act",
                    f"Spray Bordeaux on {b.code} tomorrow",
                    f"Leaf rust on {b.code}'s Arabica (learned): {why}. Last Bordeaux "
                    f"{'never' if last == date.min else last} (gap {gap} days); tomorrow's rain {rain:.1f} mm.",
                    {
                        "risk": round(float(r.risk), 3),
                        "rust": round(rust, 3),
                        "rust_weather": wet,
                        "engine": "learned",
                    },
                )
            )
        return out


LEARNED["pest"] = LearnedPestBrain


SERVICE_RISK_COSTLY = (
    0.10  # the breakdown model's risk at which a costly machine is offered a service
)


class LearnedHerdBrain(HerdBrain):
    """The Herd brain, feeding from the new hive-stores forecast and offering services only for
    machines whose breakdown is costly in their season, from the new breakdown model (M2:
    breakdowns are mostly chance; routine preventive service doesn't pay)."""

    title = "Herd, hives & machines brain (learned)"

    @rule
    def feed_hives(self, sit) -> list[Proposal]:
        """Sugar syrup for colonies short of stores now, or forecast short in two weeks (learned)."""
        from coffwe.learn import models
        from coffwe.learn.features import hive_today

        pol = sit.policy
        line, kg = float(pol.get("sugar_feed_below_kg", 0.6)), float(pol.get("sugar_feed_kg", 0.5))
        x = hive_today(sit.c, sit.today)
        if not len(x):
            return []
        x = x.assign(ahead=models.hive_stores(x))
        occupied, fed = self._occupied(sit), self._last(sit, "hive_feedings", "fed_on")
        out = []
        for r in x.itertuples(index=False):
            if r.hive not in occupied or not (r.stores < line or r.ahead < line):
                continue
            if r.hive in fed and (sit.tomorrow - fed[r.hive]).days < FED_WITHIN_DAYS:
                continue
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="urgent" if r.stores < line / 2 else "act",
                    title=f"Feed {r.hive} {kg:g} kg of sugar tomorrow",
                    evidence=f"(learned) The twin puts {r.hive}'s honey stores at {r.stores:.2f} kg; the hive-stores model forecasts "
                    f"{r.ahead:.2f} kg in two weeks (from its trend, the weather and the blossom): under your feeding line of {line:g} kg. "
                    f"Last fed {fed.get(r.hive, 'never')}.",
                    params={"action": "hive", "hive": r.hive, "do": "feed", "kg": kg},
                    start=sit.at(sit.tomorrow, 9),
                    key=f"hive:{r.hive}:feed",
                    detail={
                        "stores_kg": round(float(r.stores), 2),
                        "forecast_kg": round(float(r.ahead), 2),
                        "engine": "learned",
                    },
                )
            )
        return out

    @rule
    def service_machines(self, sit) -> list[Proposal]:
        """Hurry repairs; offer services only to costly machines in their season, by breakdown risk (learned)."""
        from coffwe.learn import models
        from coffwe.learn.features import machine_today

        out = [
            p for p in super().service_machines(sit) if p.params.get("repair")
        ]  # (repairs as before)
        x = machine_today(sit.c, sit.today)
        if not len(x):
            return out
        x = x.assign(risk=models.machine_breakdown(x))
        recent = {
            o["params"].get("asset")
            for o in sit.open_orders
            if o["params"].get("action") == "service"
        }
        for r in x.itertuples(index=False):
            months = next((m for prefix, m in CRITICAL.items() if r.asset.startswith(prefix)), None)
            if months is None or sit.tomorrow.month not in months or r.risk < SERVICE_RISK_COSTLY:
                continue
            if r.asset in recent or r.days_since_service < RECENT_SERVICE_DAYS:
                continue
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="act",
                    title=f"Service {r.asset} tomorrow",
                    evidence=f"(learned) The breakdown model gives {r.asset} a {r.risk:.0%} chance of breaking down within 30 days "
                    f"({r.usage:,.0f} on the meter since its last service, {r.usage_30d:,.0f} in the last 30 days), and a "
                    f"breakdown now would stop the season's work. (Routine services elsewhere don't pay: breakdowns are mostly chance.)",
                    params={"action": "service", "asset": r.asset},
                    start=sit.at(sit.tomorrow, 8),
                    key=f"service:{r.asset}",
                    uses={"mechanic": 1},
                    detail={"risk": round(float(r.risk), 3), "broken": False, "engine": "learned"},
                )
            )
        return out


LEARNED["herd"] = LearnedHerdBrain


class LearnedHarvestBrain(HarvestBrain):
    """The Harvest brain, sizing crews from the model of tomorrow's pickable cherry (M3) instead
    of the twin's estimate of what's ripe today."""

    title = "Harvest brain (learned)"

    @rule
    def crews(self, sit) -> list[Proposal]:
        """Send pickers where tomorrow's pickable cherry is (learned)."""
        from coffwe.learn import models
        from coffwe.learn.features import crop_frame

        pol = sit.policy
        if sit.tomorrow.weekday() not in set(pol.get("picking_days", [0, 1, 2, 3, 4, 5])):
            return []
        rain = next(
            (
                r["value"]
                for r in sit.forecast("weather_rain_mm", "estate")
                if r["day"] == sit.tomorrow
            ),
            0.0,
        )
        cutoff = float(pol.get("picking_rain_cutoff_mm", 10))
        if rain > cutoff:
            return []
        x = crop_frame(sit.c, sit.today, sit.today)
        if not len(x):
            return []
        x = x.assign(pred=models.pickable_tomorrow(x)).set_index("unit")
        threshold = float(pol.get("ripe_threshold_kg_per_plant", 0.06))
        priority = pol.get("block_priority") or {}
        rates, plants = self.rates(sit), self.plants(sit)
        out = []
        for b in BLOCKS:
            need, kg_pred, kg_over, parts = 0, 0.0, 0.0, []
            for variety in ("AR", "RB"):
                unit, n = f"{b.code}-{variety}", plants.get((b.code, variety))
                if not n or unit not in x.index:
                    continue
                p, o = float(x.at[unit, "pred"]), max(float(x.at[unit, "overripe"] or 0.0), 0.0)
                if p / n < threshold:
                    continue
                rate = rates.get(variety, DEFAULT_RATE)
                k = max(
                    1, math.ceil(float(priority.get(b.code, 1)) * p / rate)
                )  # (the forecast already counts the over-ripe: adding it again asked ~10% too many -- M3)
                need += k
                kg_pred, kg_over = kg_pred + p, kg_over + o
                parts.append(
                    f"{variety}: {p:,.0f} kg pickable tomorrow (twin today: {float(x.at[unit, 'ripe'] or 0):,.0f} kg ripe, {o:,.0f} kg over-ripe) at {rate:.1f} kg a picker-day → {k}"
                )
            if not need:
                continue
            share_over = kg_over / max(kg_pred, 1e-9)
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="urgent" if share_over >= OVERRIPE_URGENT else "act",
                    title=f"Send {need} pickers to {b.code} tomorrow",
                    evidence=f"(learned) The pickable-cherry model for {b.code}, from the twin's crop figures, today's picking and the warmth: "
                    + "; ".join(parts)
                    + f". Tomorrow's rain forecast {rain:.1f} mm (cutoff {cutoff:g} mm).",
                    params={"action": "pick", "block": b.code, "pickers": need},
                    start=sit.at(sit.tomorrow),
                    key=f"pick:{b.code}",
                    uses={"pickers": need},
                    detail={
                        "pickable_kg": round(kg_pred),
                        "overripe_kg": round(kg_over),
                        "rain_mm": round(rain, 1),
                        "engine": "learned",
                    },
                )
            )
        return out


LEARNED["harvest"] = LearnedHarvestBrain


class LearnedWaterBrain(WaterBrain):
    """The Water brain, its dry-spell rule judging stress from the available-water model (M3)
    instead of the Phase 4 soil forecast; blossom and backing irrigation as before."""

    title = "Water brain (learned)"

    @rule
    def dry_spell(self, sit) -> list[Proposal]:
        """Water a block the available-water model puts past the stress threshold within 3 days (learned)."""
        from coffwe.learn import models
        from coffwe.learn.features import water_frame

        pol = sit.policy
        threshold = float(pol.get("dry_stress_threshold", 0.6))
        mm, gap = float(pol.get("dry_irrigation_mm", 20)), int(pol.get("dry_min_gap_days", 10))
        rain_ahead = self._rain_ahead(sit, 3)
        if rain_ahead >= WET_FORECAST_MM:
            return []
        x = water_frame(sit.c, sit.today, sit.today)
        if not len(x):
            return []
        x = x.assign(pred=models.available_water_3d(x)).set_index("block")
        done = self._irrigations(sit, sit.today - timedelta(days=gap))
        opened = {code for code, _v in self._blossoms(sit)}
        pre_blossom = sit.tomorrow.month in (12, 1, 2, 3, 4)
        out = []
        for b in BLOCKS:
            if b.code not in x.index or done.get(b.code) or (pre_blossom and b.code not in opened):
                continue
            now, ahead = float(x.at[b.code, "avail"]), float(x.at[b.code, "pred"])
            low = min(now, ahead)
            stress_now, stress_low = stress_from_available(now), stress_from_available(low)
            if stress_low < threshold:
                continue
            out.append(
                self._order(
                    sit,
                    b,
                    mm,
                    "urgent" if stress_now >= threshold else "act",
                    f"Irrigate {b.code} with {mm:g} mm tomorrow (dry spell)",
                    f"(learned) Available water {max(now, 0):.0%} now; the available-water model, from the soil-water estimate, "
                    f"the rain forecast ({rain_ahead:.0f} mm over 3 days) and the weather, puts it at {max(ahead, 0):.0%} in 3 days: "
                    f"stress {stress_low:.2f} against your threshold {threshold:g}. No irrigation in the last {gap} days.",
                    "dry",
                    {
                        "available_now": round(now, 3),
                        "available_in_3d": round(ahead, 3),
                        "stress": round(stress_low, 2),
                        "rain_3d_mm": round(rain_ahead, 1),
                        "engine": "learned",
                    },
                )
            )
        return out


LEARNED["water"] = LearnedWaterBrain
