# ruff: noqa: E501  (evidence sentences read better unbroken)
"""The Herd, hives & machines brain, from what the estate knows.

It replaces the beekeeper's automatic round (honey harvests at a threshold, sugar feeding by
the policy) with decisions from the twin's hive estimates and two-week stores forecast, and adds
machine servicing from the breakdown-risk forecast and the machine log. (Cows stay with the
vet: there is no order for cow care; the twin's milk-drop alerts already call for a check.)

  feed hives     an occupied hive whose stores are under your feeding line now, or forecast
                 to be within two weeks, and not fed this week
  harvest honey  on the beekeeper's day: hives at or above your harvest threshold, not
                 harvested within your gap (the order leaves the bees what you've set)
  service        a machine the breakdown-risk forecast puts at SERVICE_RISK+ within 30 days,
                 not serviced lately -- or one broken down now (the repair is hurried)

Limits: feeding sugar needs you while your standing rule says no sugar feeding; a day out of
action for the pulper in the harvest, or the irrigation pump in the dry season, needs you.
Each service takes the mechanic (MECHANIC_JOBS a day).
"""

from datetime import timedelta

from coffwe.brains.core import Brain, Proposal, rule

SERVICE_RISK = 0.2
SERVICE_URGENT = 0.5
RECENT_SERVICE_DAYS = 30
FED_WITHIN_DAYS = 7
CRITICAL = {  # machine prefix -> months when a day out of action needs a person
    "PULPER": {11, 12, 1, 2, 3},  # the harvest
    "PUMP": {1, 2, 3, 4},  # blossom and dry-season irrigation
}


class HerdBrain(Brain):
    def needs(self, sit):
        return [(f"hive:{h}", "stores_kg") for h in sorted(self._occupied(sit))]

    name = "herd"
    title = "Herd, hives & machines brain"
    about = "Hive feeding and honey harvests from the twin's stores; machine service from the risk forecast"

    # --- what it reads ------------------------------------------------------------------------

    def _occupied(self, sit) -> set[str]:
        return {
            h.strip()
            for (h,) in sit.rows(
                "SELECT h.code FROM bee_colonies c JOIN hives h ON h.id = c.hive_id"
                " WHERE c.established_on <= %s AND (c.ended_on IS NULL OR c.ended_on > %s)",
                (sit.today, sit.today),
            )
        }

    def _last(self, sit, table: str, col: str) -> dict:
        return {
            h.strip(): d
            for h, d in sit.rows(
                f"SELECT h.code, max(x.{col}) FROM {table} x JOIN hives h ON h.id = x.hive_id"
                f" WHERE x.{col} <= %s GROUP BY 1",
                (sit.today,),
            )
        }

    # --- rules --------------------------------------------------------------------------------

    @rule
    def feed_hives(self, sit) -> list[Proposal]:
        """Sugar syrup for colonies short of stores, now or in two weeks."""
        pol = sit.policy
        line, kg = float(pol.get("sugar_feed_below_kg", 0.6)), float(pol.get("sugar_feed_kg", 0.5))
        fed = self._last(sit, "hive_feedings", "fed_on")
        out = []
        for hive in sorted(self._occupied(sit)):
            est = sit.estimate(f"hive:{hive}", "stores_kg")
            if est is None:
                continue
            ahead = sit.forecast("hive_stores", f"hive:{hive}")
            later = ahead[0]["value"] if ahead else None
            low_now, low_soon = est[0] < line, later is not None and later < line
            if not (low_now or low_soon):
                continue
            if hive in fed and (sit.tomorrow - fed[hive]).days < FED_WITHIN_DAYS:
                continue
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="urgent" if est[0] < line / 2 else "act",
                    title=f"Feed {hive} {kg:g} kg of sugar tomorrow",
                    evidence=f"The twin puts {hive}'s honey stores at {est[0]:.2f} kg (±{2 * (est[1] or 0):.2f})"
                    + (f", forecast {later:.2f} kg in two weeks" if later is not None else "")
                    + f": under your feeding line of {line:g} kg. Last fed {fed.get(hive, 'never')}.",
                    params={"action": "hive", "hive": hive, "do": "feed", "kg": kg},
                    start=sit.at(sit.tomorrow, 9),
                    key=f"hive:{hive}:feed",
                    detail={
                        "stores_kg": round(est[0], 2),
                        "forecast_kg": None if later is None else round(later, 2),
                    },
                )
            )
        return out

    @rule
    def harvest_honey(self, sit) -> list[Proposal]:
        """On the beekeeper's day: harvest hives holding enough honey, leaving the bees theirs."""
        pol = sit.policy
        if sit.tomorrow.weekday() != int(pol.get("hive_round_day", 5)):
            return []
        min_kg, leave = float(pol.get("honey_min_kg", 1.8)), float(pol.get("honey_leave_kg", 0.5))
        gap = int(pol.get("honey_min_gap_days", 30))
        last = self._last(sit, "honey_harvests", "harvested_on")
        out = []
        for hive in sorted(self._occupied(sit)):
            est = sit.estimate(f"hive:{hive}", "stores_kg")
            if est is None or est[0] < min_kg:
                continue
            if hive in last and (sit.tomorrow - last[hive]).days < gap:
                continue
            ahead = sit.forecast("hive_stores", f"hive:{hive}")
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency="watch",
                    title=f"Harvest honey from {hive} tomorrow (about {est[0] - leave:.1f} kg)",
                    evidence=f"The twin puts {hive}'s stores at {est[0]:.2f} kg (±{2 * (est[1] or 0):.2f}), at or above your "
                    f"harvest threshold of {min_kg:g} kg; last harvest {last.get(hive, 'never')} (gap {gap} days). "
                    f"The bees keep {leave:g} kg."
                    + (
                        f" Forecast stores in two weeks: {ahead[0]['value']:.2f} kg."
                        if ahead
                        else ""
                    ),
                    params={"action": "hive", "hive": hive, "do": "harvest"},
                    start=sit.at(sit.tomorrow, 9),
                    key=f"hive:{hive}:harvest",
                    detail={"stores_kg": round(est[0], 2)},
                )
            )
        return out

    @rule
    def service_machines(self, sit) -> list[Proposal]:
        """Service machines at risk of breaking down; hurry the repair of one that has."""
        risk = {r["entity"].split(":", 1)[1]: r["value"] for r in sit.forecast("machine_failure")}
        recent = {
            a.strip()
            for (a,) in sit.rows(
                "SELECT a.code FROM asset_events e JOIN assets a ON a.id = e.asset_id"
                " WHERE e.event_type IN ('maintenance', 'repair') AND e.occurred_on > %s AND e.occurred_on <= %s",
                (sit.today - timedelta(days=RECENT_SERVICE_DAYS), sit.today),
            )
        }
        # broken: the twin's alert *and* still faulty in the latest machine log (the alert
        # lingers a day after the repair -- P5 M4: repairs ordered for repaired machines)
        faulty_now = {
            e.split(":", 1)[1]
            for e, status in sit.rows(
                "SELECT DISTINCT ON (entity) entity, status FROM entity_state"
                " WHERE entity LIKE 'asset:%%' AND time <= %s ORDER BY entity, time DESC",
                (sit.now,),
            )
            if status == "faulty"
        }
        # ...and services already ordered (today's isn't in the machine log till the day's books
        # are written -- P5 M4: valves serviced two days running)
        recent |= {
            o["params"].get("asset")
            for o in sit.open_orders
            if o["params"].get("action") == "service"
        }
        broken = {
            a["entity"].split(":", 1)[1]
            for a in sit.alerts
            if a["kind"] == "broken down" and a["entity"].split(":", 1)[1] in faulty_now
        }
        out = []
        for asset in sorted(set(risk) | broken):
            p = risk.get(asset, 0.0)
            if asset in broken:
                urgency, why = (
                    "urgent",
                    f"{asset} is broken down (the twin's alert): hurry the repair",
                )
            elif p >= SERVICE_RISK and asset not in recent:
                urgency = "urgent" if p >= SERVICE_URGENT else "act"
                why = (
                    f"the breakdown-risk forecast gives {asset} a {p:.0%} chance of failing within 30 days "
                    f"(about {p / 0.015:.0f}× the usual rate); not serviced in the last {RECENT_SERVICE_DAYS} days"
                )
            else:
                continue
            out.append(
                Proposal(
                    brain=self.name,
                    rule="",
                    urgency=urgency,
                    title=f"{'Repair' if asset in broken else 'Service'} {asset} tomorrow",
                    evidence=why[0].upper() + why[1:] + ".",
                    params={"action": "service", "asset": asset}
                    | ({"repair": True} if asset in broken else {}),
                    start=sit.at(sit.tomorrow, 8),
                    key=f"service:{asset}",
                    uses={"mechanic": 1},
                    detail={"risk": round(p, 3), "broken": asset in broken},
                )
            )
        return out

    # --- limits ------------------------------------------------------------------------------

    def limits(self, sit, p: Proposal) -> str | None:
        a = p.params
        if a.get("do") == "feed" and not sit.policy.get("sugar_feeding", False):
            return "your standing rule says no sugar feeding (Manage → Policies → Hives & cattle)"
        if a.get("action") == "service":
            for prefix, months in CRITICAL.items():
                if (
                    a["asset"].startswith(prefix)
                    and p.start.month in months
                    and not p.detail.get("broken")
                ):
                    return f"{a['asset']} is needed this time of year: a day out of action for a service needs your OK"
        return None
