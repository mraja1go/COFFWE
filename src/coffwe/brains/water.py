# ruff: noqa: E501  (evidence sentences read better unbroken)
"""The Water brain: irrigation, from what the estate knows.

The baseline manager it replaces forces blossom irrigation from the *true* blossom state. This
brain uses the blossom diary (what the supervisor records), the twin's soil water and its
7-day forecast, the rain forecast, and the orders already given. Three rules:

  blossom   Jan-Apr: a block whose coffee hasn't blossomed by the policy date (the showers
            failed), with no blossom-sized rain forecast, gets blossom irrigation -- once.
  backing   some days after a blossom, if no real rain has followed and none is forecast,
            one more irrigation so the flowers set fruit -- once.
  dry spell a block forecast to pass the stress threshold within 3 days, with no real rain
            forecast and no irrigation lately -- except from December until the block has
            blossomed: coffee is meant to be dry then (the stress readies the flowers; the
            blossom rule decides when to water).

Limits (when the brain may act): at most MAX_MM per order; the reservoir's reserve (the
orchestrator shares out the water above it); and dry-spell watering needs you whenever your
standing rule says "no dry-season irrigation".
"""

from datetime import date, timedelta

from coffwe.brains.core import Brain, Proposal, rule
from coffwe.estate_data import BLOCKS

MAX_MM = 40.0
BLOSSOM_RAIN_MM = 20.0  # a forecast shower this size would open the blossom by itself
BACKING_RAIN_MM = 10.0  # rain since the blossom that makes backing unnecessary
WET_FORECAST_MM = 10.0  # forecast rain over the next 3 days that waters a dry block
STRESS_P = 0.45  # FAO-56 depletion fraction for coffee (the soil model's)
M2_PER_ACRE = 4046.86


def stress_from_available(a: float) -> float:
    """Soil-water stress (1 - Ks, FAO-56) from the twin's available-water share."""
    return 1 - min(1.0, max(0.0, a) / (1 - STRESS_P))


def water_m3(block, mm: float) -> float:
    return mm / 1000 * float(block.area_acres - block.buffer_acres) * M2_PER_ACRE


class WaterBrain(Brain):
    def needs(self, sit):
        return [(f"block:{b.code}", "available_water") for b in BLOCKS]

    name = "water"
    title = "Water brain"
    about = "Blossom, backing and dry-spell irrigation, within the reservoir"

    # --- what it reads ------------------------------------------------------------------------

    def _rain_ahead(self, sit, days: int) -> float:
        """Expected rain over the next `days` days (the twin's corrected forecast)."""
        rows = [r for r in sit.forecast("weather_rain_mm", "estate") if r["day"] > sit.today]
        return sum(r["value"] for r in rows[:days])

    @staticmethod
    def _season_start(sit) -> date | None:
        """Where this blossom season began: 1 January of the year the coming blossom falls in.
        From July to December the next blossom season hasn't begun (the last one fed the crop
        now on the bushes)."""
        return date(sit.tomorrow.year, 1, 1) if sit.tomorrow.month <= 6 else None

    def _blossoms(self, sit) -> dict[tuple[str, str], date]:
        """(block, variety) -> the day this season's blossom opened (the diary: >= half open)."""
        out = {}
        start = self._season_start(sit)
        if start is None:
            return out
        for code, variety, day in sit.rows(
            "SELECT b.code, r.variety, min(r.opened_on) FROM blossom_records r JOIN blocks b"
            " ON b.id = r.block_id WHERE r.opened_on >= %s AND r.opened_on <= %s"
            " AND r.opened_pct >= 50 GROUP BY 1, 2",
            (start, sit.today),
        ):
            out[(code.strip(), variety.strip())] = day
        return out

    def _irrigations(self, sit, since: date) -> dict[str, list[tuple[date, float]]]:
        """block -> [(day, mm)] irrigation orders since `since` (done or to come)."""
        out: dict = {}
        for params, start in sit.rows(
            "SELECT params, start_at FROM control_log WHERE kind = 'order'"
            " AND params->>'action' = 'irrigate' AND start_at >= %s AND status <> 'cancelled'",
            (sit.at(since),),
        ):
            out.setdefault(params.get("block"), []).append(
                (start.astimezone(sit.now.tzinfo).date(), float(params.get("mm", 25)))
            )
        return out

    def _order(self, sit, b, mm: float, urgency: str, title: str, evidence: str, kind: str, detail):
        return Proposal(
            brain=self.name,
            rule="",
            title=title,
            evidence=evidence,
            urgency=urgency,
            params={"action": "irrigate", "block": b.code, "mm": round(mm)},
            start=sit.at(sit.tomorrow),
            key=f"irrigate:{b.code}:{kind}",
            uses={"water_m3": round(water_m3(b, mm))},
            detail=detail,
        )

    # --- rules --------------------------------------------------------------------------------

    @rule
    def blossom(self, sit) -> list[Proposal]:
        """Force the blossom where the showers failed (Jan-Apr), once a season."""
        if not 1 <= sit.tomorrow.month <= 4:
            return []
        pol, rain = sit.policy, self._rain_ahead(sit, 2)
        opened = self._blossoms(sit)
        done = self._irrigations(sit, self._season_start(sit) or sit.today)
        out = []
        for b in BLOCKS:
            for variety, key in (("RB", "robusta_blossom_by"), ("AR", "arabica_blossom_by")):
                if variety not in b.plantings:
                    continue
                m, d = pol.get(key)
                # (tomorrow's year: on 31 December "this year's" 20 February is long past --
                # P5 M4: every brain-run estate forced its blossom on 1 January)
                if sit.tomorrow < date(sit.tomorrow.year, m, d) or (b.code, variety) in opened:
                    continue
                mm = float(pol.get("blossom_mm", 25))
                if any(x >= 0.8 * mm for _, x in done.get(b.code, [])):
                    continue  # (already forced this season)
                if rain >= BLOSSOM_RAIN_MM:
                    continue  # (the forecast shower should do it)
                out.append(
                    self._order(
                        sit,
                        b,
                        mm,
                        "act",
                        f"Blossom irrigation for {b.code} ({variety}): {mm:g} mm tomorrow",
                        f"No {variety} blossom recorded in the diary for {b.code} by {d} {date(2000, m, 1):%b} "
                        f"(the policy date); forecast rain over the next 2 days {rain:.0f} mm, under the "
                        f"{BLOSSOM_RAIN_MM:g} mm a blossom shower needs.",
                        "blossom",
                        {"variety": variety, "rain_2d_mm": round(rain, 1)},
                    )
                )
                break  # (one blossom irrigation per block)
        return out

    @rule
    def backing(self, sit) -> list[Proposal]:
        """A backing irrigation some days after the blossom if no real rain has followed."""
        if not 1 <= sit.tomorrow.month <= 5:
            return []
        pol = sit.policy
        after = int(pol.get("backing_after_days", 18))
        mm = float(pol.get("backing_mm", 25))
        opened = self._blossoms(sit)
        done = self._irrigations(sit, self._season_start(sit) or sit.today)
        rain_ahead = self._rain_ahead(sit, 3)
        out = []
        for b in BLOCKS:
            days = [d for (code, _v), d in opened.items() if code == b.code]
            forced = [
                d for d, x in done.get(b.code, []) if x >= 0.8 * float(pol.get("blossom_mm", 25))
            ]
            start = max(days + forced, default=None)
            if start is None or (sit.tomorrow - start).days < after:
                continue
            if any(d > start for d, _ in done.get(b.code, []) if d not in forced):
                continue  # (already backed)
            (since,) = sit.rows(
                "SELECT coalesce(sum(rain_mm), 0) FROM weather_register WHERE day > %s AND day <= %s",
                (start, sit.today),
            )[0]
            if float(since) >= BACKING_RAIN_MM or rain_ahead >= BACKING_RAIN_MM:
                continue
            out.append(
                self._order(
                    sit,
                    b,
                    mm,
                    "act",
                    f"Backing irrigation for {b.code}: {mm:g} mm tomorrow",
                    f"Blossom on {start}, {(sit.tomorrow - start).days} days ago; only {float(since):.0f} mm "
                    f"of rain since and {rain_ahead:.0f} mm forecast over 3 days (under "
                    f"{BACKING_RAIN_MM:g} mm): the flowers need water to set fruit.",
                    "backing",
                    {"blossom": str(start), "rain_since_mm": round(float(since), 1)},
                )
            )
        return out

    @rule
    def dry_spell(self, sit) -> list[Proposal]:
        """Water a block forecast to pass the stress threshold within 3 days."""
        pol = sit.policy
        threshold = float(pol.get("dry_stress_threshold", 0.6))
        mm = float(pol.get("dry_irrigation_mm", 20))
        gap = int(pol.get("dry_min_gap_days", 10))
        rain_ahead = self._rain_ahead(sit, 3)
        if rain_ahead >= WET_FORECAST_MM:
            return []
        done = self._irrigations(sit, sit.today - timedelta(days=gap))
        opened = {code for code, _v in self._blossoms(sit)}
        pre_blossom = sit.tomorrow.month in (12, 1, 2, 3, 4)
        out = []
        for b in BLOCKS:
            est = sit.estimate(f"block:{b.code}", "available_water")
            if est is None or done.get(b.code):
                continue
            if pre_blossom and b.code not in opened:
                continue  # (dry before the blossom is wanted)
            ahead = [
                r["detail"].get("available")
                for r in sit.forecast("soil_moisture", f"block:{b.code}")
            ]
            ahead = [a for a in ahead[:3] if a is not None]
            low = min([est[0], *ahead])
            stress_now, stress_low = stress_from_available(est[0]), stress_from_available(low)
            if stress_low < threshold:
                continue
            urgency = "urgent" if stress_now >= threshold else "act"
            out.append(
                self._order(
                    sit,
                    b,
                    mm,
                    urgency,
                    f"Irrigate {b.code} with {mm:g} mm tomorrow (dry spell)",
                    f"Available water {max(est[0], 0):.0%} now (±{(est[1] or 0) * 2:.0%}), forecast down to {max(low, 0):.0%} within 3 "
                    f"days: stress {stress_low:.2f} against your threshold {threshold:g}. Forecast rain "
                    f"{rain_ahead:.0f} mm over 3 days; no irrigation in the last {gap} days.",
                    "dry",
                    {
                        "available_now": round(est[0], 3),
                        "available_low": round(low, 3),
                        "stress": round(stress_low, 2),
                        "rain_3d_mm": round(rain_ahead, 1),
                    },
                )
            )
        return out

    # --- limits ------------------------------------------------------------------------------

    def limits(self, sit, p: Proposal) -> str | None:
        if float(p.params.get("mm", 0)) > MAX_MM:
            return f"more than {MAX_MM:g} mm in one go"
        if p.key.endswith(":dry") and not sit.policy.get("dry_irrigation", False):
            return "your standing rule says no dry-season irrigation (Manage → Policies → Water)"
        return None
