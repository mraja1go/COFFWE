# ruff: noqa: E501  (evidence sentences read better unbroken)
"""The Pest brain: sprays and field hygiene, from what the estate knows.

The baseline manager it replaces sprays from a sample of the *true* infestation on scouting
days. This brain uses the estate's scouting records (people and the rover; graded bushes and
bored berries), the twin's pest-risk forecasts and its leaf-rust-weather alerts, the spray log,
the twin's crop estimate (is there a crop for the borer, is the harvest over?) and tomorrow's
rain forecast. Three rules:

  beauveria  the berry borer: bored berries in the last week's scouting past EARLY_ACTION of
             your threshold (or the borer-risk forecast at RISK_ACT+), berries on the bushes,
             the spray gap respected. The borer grows fast and scouting looks back, so waiting
             for the threshold itself means acting after it's crossed (Phase 5 M4: the first rule
             -- a 14-day average at the full threshold -- caught 18% of the weeks the true borer
             was past 5%; acting at 70% of it on the last 7 days caught them all, with false
             alarms in 3% of the low weeks). Scouting counts only where MIN_SCOUTED bushes were
             graded for borer; and the weekly pheromone-trap catch (every block, scouted or
             not) acts at TRAP_ACT beetles a trap, or TRAP_ACT_UNSCOUTED where the scouts
             haven't been. (Seed 5151's borer peak was in a block nobody had scouted that week.
             On four runs' records, catch per trap tracked the true borer closely (r = 0.73);
             scouting alone caught 75% of the block-weeks past 5%, scouting with the traps 92%,
             false alarms 5% -> 10% of the low weeks -- a cheap, biological spray.)
  bordeaux   leaf rust on Arabica: scouted rust past your threshold *and* infection weather
             (the rust-risk forecast, or a leaf-rust-weather alert) -- Bordeaux protects new
             leaves, so it isn't wasted on dry weeks when rust can't spread
  gleaning   once a block's harvest is over (Feb-May), collect the fallen berries, once a season

No spray on a day with more than SPRAY_RAIN_MM forecast (it washes off). Each job takes a field
gang. Limit: copper, the organic standard's cap (about 6 kg Cu a hectare a year, i.e.
COPPER_SULPHATE_KG_HA_YEAR of copper sulphate): a Bordeaux spray beyond it needs you.
"""

from datetime import date, timedelta

from coffwe.brains.core import Brain, Proposal, rule
from coffwe.estate_data import BLOCKS

SCOUT_DAYS = 14  # (leaf rust: two weeks of graded bushes)
BORER_DAYS = 7  # (the berry borer: the last week only -- it grows fast)
EARLY_ACTION = 0.7  # act on the borer at this share of your threshold (an action threshold)
RISK_ACT = 0.5  # a forecast chance this high acts before the scouts see it
MIN_SCOUTED = 10  # bushes graded for borer in the week, for the scouting to count
TRAP_ACT = 30.0  # beetles a trap in the weekly count (about 5% of berries bored, r = 0.73)
TRAP_ACT_UNSCOUTED = 25.0  # ...where the scouts haven't looked (the traps are all there is)
TRAP_DAYS = 8  # the latest count (traps are counted on Saturdays)
RUST_WEATHER_RISK = 0.5
SPRAY_RAIN_MM = 5.0
BORDEAUX_CUSO4_KG_ACRE = 2.0  # (the estate's 1% Bordeaux: equal copper sulphate and lime)
COPPER_SULPHATE_KG_HA_YEAR = 24.0  # ~6 kg copper (25% of copper sulphate)
ACRES_PER_HA = 2.4711
HARVEST_LEFT_KG_PER_PLANT = 0.03  # less than this left (hanging + to come) = the harvest is over


class PestBrain(Brain):
    def needs(self, sit):
        return [
            (f"crop:{b.code}-{v}", "hanging_kg")
            for b in BLOCKS
            for v in ("AR", "RB")
            if v in b.plantings
        ]

    name = "pest"
    title = "Pest brain"
    about = "Beauveria and Bordeaux sprays and gleaning, from scouting and the risk forecasts"

    # --- what it reads ------------------------------------------------------------------------

    def _scouting(self, sit, days: int = SCOUT_DAYS) -> dict[tuple[str, str], dict]:
        """(block, variety) -> rust share (graded 2+), bored share, bushes seen: the last `days` days."""
        out = {}
        for b, v, rust, bored, n, n_bored in sit.rows(
            "SELECT split_part(tag, '-', 1), split_part(tag, '-', 2),"
            " avg((rust_class >= 2)::int) FILTER (WHERE rust_class IS NOT NULL),"
            " avg(bored_of_30 / 30.0) FILTER (WHERE bored_of_30 IS NOT NULL), count(*),"
            " count(*) FILTER (WHERE bored_of_30 IS NOT NULL)"
            " FROM plant_observations WHERE day > %s AND day <= %s AND source IN ('person', 'rover')"
            " GROUP BY 1, 2",
            (sit.today - timedelta(days=days), sit.today),
        ):
            out[(b, v)] = {
                "rust": None if rust is None else float(rust),
                "bored": None if bored is None else float(bored),
                "n": int(n),
                "n_bored": int(n_bored),
            }
        return out

    def _traps(self, sit) -> dict[str, tuple[date, float]]:
        """block -> (counted on, beetles a trap): the latest weekly pheromone-trap count."""
        return {
            b.strip(): (day, float(per_trap))
            for b, day, per_trap in sit.rows(
                "SELECT DISTINCT ON (b.code) b.code, t.counted_on, t.catch::float / t.traps"
                " FROM trap_counts t JOIN blocks b ON b.id = t.block_id"
                " WHERE t.counted_on > %s AND t.counted_on <= %s ORDER BY b.code, t.counted_on DESC",
                (sit.today - timedelta(days=TRAP_DAYS), sit.today),
            )
        }

    def _sprays(self, sit) -> dict[tuple[str, str], list[date]]:
        """(block, 'bordeaux' / 'beauveria' / 'gleaning') -> days done (the spray log + orders to come)."""
        out: dict = {}
        for code, action, day in sit.rows(
            "SELECT b.code, l.action, l.done_on FROM ipm_log l JOIN blocks b ON b.id = l.block_id"
            " WHERE l.done_on > %s AND l.done_on <= %s",
            (sit.today - timedelta(days=400), sit.today),
        ):
            kind = action.split(" ")[0]
            out.setdefault((code.strip(), kind), []).append(day)
        for o in sit.open_orders:
            a = o["params"]
            kind = (
                a.get("product", "bordeaux")
                if a.get("action") == "spray"
                else ("gleaning" if a.get("action") == "glean" else None)
            )
            if kind and a.get("block"):
                out.setdefault((a["block"], kind), []).append(
                    o["start"].astimezone(sit.now.tzinfo).date()
                )
        return out

    def _rain_tomorrow(self, sit) -> float:
        return next(
            (
                r["value"]
                for r in sit.forecast("weather_rain_mm", "estate")
                if r["day"] == sit.tomorrow
            ),
            0.0,
        )

    def _risk(self, sit, model: str, unit: str) -> float | None:
        r = sit.forecast(model, f"crop:{unit}")
        return r[0]["value"] if r else None

    def _spray(
        self, sit, b, product: str, urgency: str, title: str, evidence: str, detail: dict
    ) -> Proposal:
        return Proposal(
            brain=self.name,
            rule="",
            title=title,
            evidence=evidence,
            urgency=urgency,
            params={"action": "spray", "block": b.code, "product": product},
            start=sit.at(sit.tomorrow, 7),
            key=f"spray:{b.code}:{product}",
            uses={"field_gang": 1},
            detail=detail,
        )

    # --- rules --------------------------------------------------------------------------------

    @rule
    def beauveria(self, sit) -> list[Proposal]:
        """Beauveria against the berry borer where it's past the threshold (or about to be)."""
        pol = sit.policy
        threshold, gap = (
            float(pol.get("borer_threshold", 0.05)),
            int(pol.get("beauveria_gap_days", 21)),
        )
        rain = self._rain_tomorrow(sit)
        if rain > SPRAY_RAIN_MM:
            return []
        scout, done = self._scouting(sit, BORER_DAYS), self._sprays(sit)
        traps = self._traps(sit)
        act_at = EARLY_ACTION * threshold
        out = []
        for b in BLOCKS:
            units = [v for v in ("AR", "RB") if v in b.plantings]
            berries = sum(
                (sit.estimate(f"crop:{b.code}-{v}", "hanging_kg") or (0, 0))[0]
                + (sit.estimate(f"crop:{b.code}-{v}", "green_kg") or (0, 0))[0]
                for v in units
            )
            if berries <= 0:
                continue  # (no berries for the beetles: nothing to protect)
            last = max(done.get((b.code, "beauveria"), [date.min]))
            if (sit.tomorrow - last).days < gap:
                continue
            seen = sum(scout.get((b.code, v), {}).get("n_bored", 0) for v in units)
            scouted = seen >= MIN_SCOUTED
            bored = max(
                (scout.get((b.code, v), {}).get("bored") or 0.0 for v in units), default=0.0
            )
            bored = bored if scouted else 0.0  # (a handful of bushes says little)
            risk = max(
                (self._risk(sit, "borer_risk", f"{b.code}-{v}") or 0.0 for v in units), default=0.0
            )
            counted, per_trap = traps.get(b.code, (None, 0.0))
            trap_act = TRAP_ACT if scouted else TRAP_ACT_UNSCOUTED
            if bored < act_at and risk < RISK_ACT and per_trap < trap_act:
                continue
            if bored >= act_at:
                why = (
                    f"scouts found {bored:.1%} of sampled berries bored in the last {BORER_DAYS} days, past the action level of "
                    f"{act_at:.1%} ({EARLY_ACTION:.0%} of your {threshold:.0%} threshold: the borer grows fast, so act before it's crossed)"
                )
            elif per_trap >= trap_act:
                why = (
                    f"the pheromone traps caught {per_trap:.0f} beetles a trap in the count of {counted}, past the action level of "
                    f"{trap_act:.0f} (a catch that size goes with about {threshold:.0%} of berries bored)"
                    + (
                        ""
                        if scouted
                        else f"; only {seen} bushes were graded for borer here in the last {BORER_DAYS} days, so the traps are the best guide"
                    )
                )
            else:
                why = f"the borer-risk forecast gives {risk:.0%} for crossing {threshold:.0%} within 4 weeks"
            urgent = bored >= 2 * threshold or per_trap >= 2 * TRAP_ACT
            out.append(
                self._spray(
                    sit,
                    b,
                    "beauveria",
                    "urgent" if urgent else "act",
                    f"Spray Beauveria on {b.code} tomorrow",
                    f"Berry borer in {b.code}: {why}; {berries:,.0f} kg of berries on the bushes; last Beauveria "
                    f"{'never' if last == date.min else last} (gap {gap} days); tomorrow's rain forecast {rain:.1f} mm.",
                    {
                        "bored": round(bored, 3),
                        "risk": round(risk, 2),
                        "trap_per_trap": round(per_trap, 1),
                        "scouted": seen,
                        "rain_mm": round(rain, 1),
                    },
                )
            )
        return out

    @rule
    def bordeaux(self, sit) -> list[Proposal]:
        """Bordeaux on Arabica where rust is past the threshold and the weather favours infection."""
        pol = sit.policy
        threshold, gap = (
            float(pol.get("rust_threshold", 0.08)),
            int(pol.get("bordeaux_gap_days", 30)),
        )
        rain = self._rain_tomorrow(sit)
        if rain > SPRAY_RAIN_MM:
            return []
        scout, done = self._scouting(sit), self._sprays(sit)
        weather = {a["entity"] for a in sit.alerts if a["kind"] == "rust weather"}
        out = []
        for b in BLOCKS:
            if "AR" not in b.plantings:
                continue
            last = max(done.get((b.code, "bordeaux"), [date.min]))
            if (sit.tomorrow - last).days < gap:
                continue
            seen = scout.get((b.code, "AR"), {})
            rust = seen.get("rust") or 0.0
            risk = self._risk(sit, "rust_risk", f"{b.code}-AR") or 0.0
            wet = f"block:{b.code}" in weather
            if rust < threshold or not (wet or risk >= RUST_WEATHER_RISK):
                continue
            out.append(
                self._spray(
                    sit,
                    b,
                    "bordeaux",
                    "urgent" if rust >= 2 * threshold else "act",
                    f"Spray Bordeaux on {b.code} tomorrow",
                    f"Leaf rust on {b.code}'s Arabica: {rust:.0%} of {seen.get('n', 0)} scouted bushes at grade 2+ in the last "
                    f"{SCOUT_DAYS} days (threshold {threshold:.0%}), and infection weather: "
                    + (
                        "a leaf-rust-weather alert is open"
                        if wet
                        else f"the rust-risk forecast gives {risk:.0%}"
                    )
                    + f". Last Bordeaux {'never' if last == date.min else last} (gap {gap} days); tomorrow's rain {rain:.1f} mm.",
                    {"rust": round(rust, 3), "risk": round(risk, 2), "rust_weather": wet},
                )
            )
        return out

    @rule
    def gleaning(self, sit) -> list[Proposal]:
        """Collect the fallen berries once a block's harvest is over (Feb-May), once a season."""
        if not 2 <= sit.tomorrow.month <= 5 or not sit.policy.get("gleaning", True):
            return []
        done = self._sprays(sit)
        plants = dict(
            ((b.strip(), v.strip()), n)
            for b, v, n in sit.rows(
                "SELECT b.code, s.code, count(*) FROM plants p JOIN blocks b ON b.id = p.block_id"
                " JOIN species s ON s.id = p.species_id WHERE s.code IN ('AR', 'RB') GROUP BY 1, 2"
            )
        )
        out = []
        for b in BLOCKS:
            if any(d >= date(sit.tomorrow.year, 1, 1) for d in done.get((b.code, "gleaning"), [])):
                continue
            units = [v for v in ("AR", "RB") if (b.code, v) in plants]
            left = [
                (sit.estimate(f"crop:{b.code}-{v}", "season_left_kg") or (None, None))[0]
                for v in units
            ]
            if not units or any(x is None for x in left):
                continue
            per_plant = sum(left) / sum(plants[(b.code, v)] for v in units)
            if per_plant >= HARVEST_LEFT_KG_PER_PLANT:
                continue
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="act",
                    title=f"Glean {b.code} tomorrow",
                    evidence=f"The twin says {b.code}'s harvest is over: {sum(left):,.0f} kg left to pick "
                    f"({per_plant * 1000:.0f} g a bush). Collecting the fallen berries now starves the berry borer of "
                    f"next season's breeding places.",
                    params={"action": "glean", "block": b.code},
                    start=sit.at(sit.tomorrow, 7),
                    key=f"glean:{b.code}",
                    uses={"field_gang": 1},
                    detail={"left_kg": round(sum(left))},
                )
            )
        return out

    # --- limits ------------------------------------------------------------------------------

    def limits(self, sit, p: Proposal) -> str | None:
        if p.params.get("product") != "bordeaux":
            return None
        b = next(x for x in BLOCKS if x.code == p.params["block"])
        sprays = [
            d for d in self._sprays(sit).get((b.code, "bordeaux"), []) if d.year == p.start.year
        ]
        kg_ha = (len(sprays) + 1) * BORDEAUX_CUSO4_KG_ACRE * ACRES_PER_HA
        if kg_ha > COPPER_SULPHATE_KG_HA_YEAR:
            return (
                f"copper: this would be Bordeaux spray no. {len(sprays) + 1} on {b.code} this year, "
                f"{kg_ha:.0f} kg copper sulphate a hectare against the organic cap of {COPPER_SULPHATE_KG_HA_YEAR:g}"
            )
        return None
