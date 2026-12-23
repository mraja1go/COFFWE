# ruff: noqa: E501  (evidence sentences read better unbroken)
"""The Harvest brain: tomorrow's picking crews, from what the estate knows.

The baseline manager it replaces sends pickers by the *true* ripe cherry. This brain uses the
twin's estimate of the ripe and over-ripe cherry hanging in each block (from the blossom
diary, crop count, ripeness scouting and the picking register), the estate's own picking
rates (kg per picker-day, from the per-picker records), tomorrow's rain forecast, and the
pickers on the muster.

  crews     for each block worth a round (ripe + over-ripe above the policy's threshold per
            bush): pickers = (ripe + 2 x over-ripe) / the variety's picking rate -- over-ripe
            counts double, it falls soon. The orchestrator shares out the pickers on hand,
            most urgent first.

Limits: none beyond the pickers on hand (sending pickers is routine work).
"""

import math
from datetime import timedelta
from functools import cached_property

from coffwe.brains.core import Brain, Proposal, rule
from coffwe.estate_data import BLOCKS

DEFAULT_RATE = 20.0  # kg cherry per picker-day, if the records have nothing yet
OVERRIPE_URGENT = 0.4  # share of the hanging cherry over-ripe: losing it soon


class HarvestBrain(Brain):
    def needs(self, sit):
        return [
            (f"crop:{b.code}-{v}", "ripe_kg")
            for b in BLOCKS
            for v in ("AR", "RB")
            if v in b.plantings
        ]

    name = "harvest"
    title = "Harvest brain"
    about = "Tomorrow's picking crews from the twin's ripe-cherry estimate"

    @cached_property
    def _plants(self) -> dict[tuple[str, str], int]:
        return {}

    def plants(self, sit) -> dict[tuple[str, str], int]:
        if not self._plants:
            for b, s, n in sit.rows(
                "SELECT b.code, s.code, count(*) FROM plants p JOIN blocks b ON b.id = p.block_id"
                " JOIN species s ON s.id = p.species_id WHERE s.code IN ('AR', 'RB') GROUP BY 1, 2"
            ):
                self._plants[(b.strip(), s.strip())] = n
        return self._plants

    def rates(self, sit) -> dict[str, float]:
        """kg cherry per picker-day by variety, from the last 120 days of per-picker records."""
        out = {}
        for variety, kg in sit.rows(
            "WITH d AS (SELECT b.harvested_on, s.code variety, p.worker_id, sum(p.cherry_kg) kg"
            " FROM harvest_picks p JOIN harvest_batches b ON b.id = p.batch_id JOIN species s"
            " ON s.id = b.species_id WHERE b.harvested_on > %s AND b.harvested_on <= %s"
            " GROUP BY 1, 2, 3) SELECT variety, avg(kg) FROM d GROUP BY 1",
            (sit.today - timedelta(days=120), sit.today),
        ):
            if kg:
                out[variety.strip()] = float(kg)
        return out

    @rule
    def crews(self, sit) -> list[Proposal]:
        """Send pickers where the twin says the ripe crop is."""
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
        threshold = float(pol.get("ripe_threshold_kg_per_plant", 0.06))
        priority = pol.get("block_priority") or {}
        rates, plants = self.rates(sit), self.plants(sit)
        out = []
        for b in BLOCKS:
            need, kg_ripe, kg_over, parts = 0, 0.0, 0.0, []
            for variety in ("AR", "RB"):
                n = plants.get((b.code, variety))
                ripe = sit.estimate(f"crop:{b.code}-{variety}", "ripe_kg")
                over = sit.estimate(f"crop:{b.code}-{variety}", "overripe_kg")
                if not n or ripe is None:
                    continue
                r, o = max(ripe[0], 0.0), max(over[0], 0.0) if over else 0.0
                if (r + o) / n < threshold:
                    continue
                rate = rates.get(variety, DEFAULT_RATE)
                weight = float(priority.get(b.code, 1))
                k = max(1, math.ceil(weight * (r + 2 * o) / rate))
                need += k
                kg_ripe, kg_over = kg_ripe + r, kg_over + o
                parts.append(
                    f"{variety}: {r:,.0f} kg ripe + {o:,.0f} kg over-ripe at {rate:.1f} kg a picker-day → {k}"
                )
            if not need:
                continue
            share_over = kg_over / max(kg_ripe + kg_over, 1e-9)
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="urgent" if share_over >= OVERRIPE_URGENT else "act",
                    title=f"Send {need} pickers to {b.code} tomorrow",
                    evidence=f"The twin's estimate of the cherry hanging in {b.code}: "
                    + "; ".join(parts)
                    + f". Over-ripe is {share_over:.0%} of it"
                    + (" (falling soon)." if share_over >= OVERRIPE_URGENT else ".")
                    + f" Tomorrow's rain forecast {rain:.1f} mm (cutoff {cutoff:g} mm).",
                    params={"action": "pick", "block": b.code, "pickers": need},
                    start=sit.at(sit.tomorrow),
                    key=f"pick:{b.code}",
                    uses={"pickers": need},
                    detail={
                        "ripe_kg": round(kg_ripe),
                        "overripe_kg": round(kg_over),
                        "rain_mm": round(rain, 1),
                    },
                )
            )
        return out
