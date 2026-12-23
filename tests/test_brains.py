# ruff: noqa: E501
"""Phase 5: the brain framework (handover, orchestrator, Inbox routing) and the Water and
Harvest brains' rules, on hand-built situations."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import psycopg
import pytest

from coffwe.brains.core import Brain, Proposal, rule
from coffwe.brains.harvest import HarvestBrain
from coffwe.brains.water import WaterBrain, stress_from_available

IST = ZoneInfo("Asia/Kolkata")


# --- the handover: the baseline stands aside -------------------------------------------------


def test_a_brain_that_is_on_takes_its_area_from_the_baseline():
    from coffwe.sim.management import BaselineManagement

    m = BaselineManagement()
    m.pol = {"brain_water": "off", "brain_harvest": "off"}
    assert not m.handed_over("water")
    for level in ("advise", "act"):
        m.pol = {"brain_water": level, "brain_harvest": level}
        m.pol |= {"brain_water_ready": True, "brain_harvest_ready": True}  # (and ready)
        assert m.handed_over("water") and m.handed_over("harvest")
        assert not m.irrigation_for(date(2027, 3, 20), None).any()  # (no baseline irrigation)


def test_brain_levels_are_checked_policies():
    from coffwe.sim.policy import DEFAULTS, validate

    assert DEFAULTS["brain_water"] == "off"  # (nothing changes until you switch one on)
    assert validate({"brain_harvest": "ACT"}) == {"brain_harvest": "act"}
    with pytest.raises(ValueError):
        validate({"brain_pest": "sometimes"})


# --- a hand-built situation ------------------------------------------------------------------


class FakeSit:
    def __init__(
        self,
        today,
        policy=None,
        estimates=None,
        forecasts=None,
        rows=None,
        pickers=45,
        open_orders=(),
        reservoir=12000.0,
    ):
        from coffwe.sim.policy import DEFAULTS

        self.today, self.tomorrow = today, today + timedelta(days=1)
        self.now = datetime.combine(today, time(19), tzinfo=IST)
        self.policy = DEFAULTS | (policy or {})
        self._est, self._fc, self._rows = estimates or {}, forecasts or {}, rows or {}
        self._pickers, self.open_orders, self.reservoir_m3 = pickers, list(open_orders), reservoir

    def at(self, day, hour=0):
        return datetime.combine(day, time(hour), tzinfo=IST)

    def level(self, brain):
        return self.policy.get(f"brain_{brain}", "off")

    def estimate(self, entity, attr):
        return self._est.get((entity, attr))

    def forecast(self, model, entity=None):
        return [r for r in self._fc.get(model, []) if entity is None or r["entity"] == entity]

    def rows(self, sql, args=()):
        for key, out in self._rows.items():
            if key in sql:
                return out
        return []

    def pickers_available(self, day):
        return self._pickers

    workers_by_status = {}


def dry_rain(today, mm=0.0):
    return {
        "weather_rain_mm": [
            {"entity": "estate", "day": today + timedelta(days=k), "value": mm, "detail": {}}
            for k in range(1, 8)
        ]
    }


# --- the Water brain -------------------------------------------------------------------------


def test_stress_follows_fao56_from_available_water():
    assert stress_from_available(1.0) == 0 and stress_from_available(0.55) == pytest.approx(0)
    assert stress_from_available(0.22) == pytest.approx(0.6, abs=0.01)  # (the default threshold)
    assert stress_from_available(0.0) == 1


def test_blossom_irrigation_where_the_diary_shows_no_blossom_by_the_policy_date():
    today = date(2027, 3, 12)  # past the Arabica date (10 Mar) and Robusta (20 Feb)
    sit = FakeSit(today, forecasts=dry_rain(today), rows={"blossom_records": [], "control_log": []})
    ps = WaterBrain().blossom(sit)
    mm = sit.policy["blossom_mm"]
    assert ps and all(p.params["action"] == "irrigate" and p.params["mm"] == round(mm) for p in ps)
    assert len({p.params["block"] for p in ps}) == len(ps)  # (once per block)
    wet = FakeSit(today, forecasts=dry_rain(today, 15.0), rows={"blossom_records": []})
    assert not WaterBrain().blossom(wet)  # (a blossom shower is forecast: leave it to the rain)


def test_no_dry_spell_watering_before_the_blossom_and_your_rule_decides_after():
    jan = date(2027, 1, 25)
    est = {(f"block:B{i}", "available_water"): (0.05, 0.02) for i in range(1, 11)}
    sit = FakeSit(jan, estimates=est, forecasts=dry_rain(jan), rows={"blossom_records": []})
    assert not WaterBrain().dry_spell(sit)  # (dry before the blossom is wanted)
    may = date(2027, 5, 5)
    sit = FakeSit(may, estimates=est, forecasts=dry_rain(may))
    ps = WaterBrain().propose(sit)
    dry = [p for p in ps if p.key.endswith(":dry")]
    assert dry and all(p.urgency == "urgent" for p in dry)
    assert all("standing rule" in p.outside_limits for p in dry)  # (dry irrigation is off)
    sit.policy["dry_irrigation"] = True
    assert all(
        p.outside_limits is None for p in WaterBrain().propose(sit) if p.key.endswith(":dry")
    )


# --- the Harvest brain -----------------------------------------------------------------------


def test_harvest_crews_follow_the_twins_ripe_crop_and_the_estates_picking_rates():
    today = date(2027, 12, 14)  # a Tuesday: tomorrow is a picking day
    est = {
        ("crop:B4-AR", "ripe_kg"): (400.0, 50.0),
        ("crop:B4-AR", "overripe_kg"): (300.0, 40.0),
        ("crop:B2-RB", "ripe_kg"): (5.0, 2.0),
        ("crop:B2-RB", "overripe_kg"): (0.0, 0.0),
    }
    sit = FakeSit(
        today,
        estimates=est,
        forecasts=dry_rain(today),
        rows={
            "harvest_picks": [("AR", 20.0)],
            "FROM plants": [("B4", "AR", 2000), ("B2", "RB", 3000)],
        },
    )
    ps = HarvestBrain().propose(sit)
    assert [p.params["block"] for p in ps] == ["B4"]  # (B2 is under the threshold per bush)
    p = ps[0]
    assert p.params == {"action": "pick", "block": "B4", "pickers": 50}  # (400 + 2 x 300) / 20
    assert p.urgency == "urgent"  # (43% over-ripe)
    rainy = FakeSit(
        today,
        estimates=est,
        forecasts=dry_rain(today, 40.0),
        rows={"FROM plants": [("B4", "AR", 2000)]},
    )
    assert not HarvestBrain().propose(rainy)  # (no picking in heavy rain)


# --- the orchestrator ------------------------------------------------------------------------


def _p(title, action, block, urgency="act", **kw):
    t = datetime(2027, 12, 15, 6, tzinfo=IST)
    params = {"action": action, "block": block} | kw.pop("params", {})
    return Proposal("test", "r", title, "because", urgency, params, t, f"{action}:{block}", **kw)


def test_settle_drops_repeats_shares_pickers_and_settles_clashes():
    from coffwe.brains import orchestrator as O

    today = date(2027, 12, 14)
    t = datetime(2027, 12, 15, 6, tzinfo=IST)
    sit = FakeSit(
        today,
        pickers=10,
        open_orders=[
            {"params": {"action": "irrigate", "block": "B1"}, "start": t, "status": "active"}
        ],
    )
    ps = [
        _p("water B1", "irrigate", "B1"),  # already ordered
        _p("8 pickers to B4", "pick", "B4", "urgent", params={"pickers": 8}, uses={"pickers": 8}),
        _p("6 pickers to B5", "pick", "B5", params={"pickers": 6}, uses={"pickers": 6}),
        _p("spray B7", "spray", "B7", "act"),
        _p("water B7", "irrigate", "B7", "urgent"),
    ]
    kept = O.settle(sit, ps)
    assert "water B1" not in [p.title for p in kept]
    b4 = next(p for p in kept if p.params["block"] == "B4")
    b5 = next(p for p in kept if p.params["block"] == "B5")
    # 10 pickers for 8 + 6 wanted: shared out by need (6 and 4), not all to the most urgent
    assert (b4.params["pickers"], b5.params["pickers"]) == (6, 4) and b5.conflict is None
    assert b5.detail["pickers_wanted"] == 6
    assert next(p for p in kept if p.title == "spray B7").conflict  # (the urgent watering wins)


class ToyBrain(Brain):
    name = "water"

    @rule
    def always(self, sit):
        return [
            _p("Irrigate B3", "irrigate", "B3", params={"mm": 20}, uses={"water_m3": 400}),
            _p("Irrigate B6 a lot", "irrigate", "B6", params={"mm": 90}),
        ]

    def limits(self, sit, p):
        return "more than 40 mm" if p.params["mm"] > 40 else None


@pytest.fixture
def conn(db_run):
    from coffwe.feed.ingest import psycopg_url
    from tests.conftest import _test_db_url

    with psycopg.connect(psycopg_url(_test_db_url())) as c:
        c.execute("DELETE FROM brain_proposals")
        c.execute("DELETE FROM brain_runs")
        c.commit()
        yield c


def test_acting_sends_whats_inside_the_limits_and_asks_about_the_rest(conn, monkeypatch):
    from coffwe.brains import orchestrator as O

    sent = []
    monkeypatch.setattr(
        O, "Situation", lambda c, now: FakeSit(date(2027, 12, 14), policy={"brain_water": "act"})
    )
    s = O.run(
        conn,
        datetime(2027, 12, 14, 19, tzinfo=IST),
        [ToyBrain()],
        lambda p: sent.append(p) or {"id": 7},
    )
    assert [p.title for p in sent] == ["Irrigate B3"] and s["sent"] == 1 and s["inbox"] == 1
    rows = dict(conn.execute("SELECT title, status FROM brain_proposals").fetchall())
    assert rows == {"Irrigate B3": "sent", "Irrigate B6 a lot": "pending"}
    why = conn.execute("SELECT why_inbox FROM brain_proposals WHERE status = 'pending'").fetchone()[
        0
    ]
    assert "40 mm" in why
    # the next plan refreshes the waiting proposal instead of adding another
    s = O.run(conn, datetime(2027, 12, 14, 20, tzinfo=IST), [ToyBrain()], lambda p: {"id": 8})
    assert (
        conn.execute("SELECT count(*) FROM brain_proposals WHERE status = 'pending'").fetchone()[0]
        == 1
    )
    assert s["refreshed"] == 1


def test_advising_sends_nothing_and_a_rejection_is_respected(conn, monkeypatch):
    from coffwe.brains import orchestrator as O

    sit = FakeSit(date(2027, 12, 14), policy={"brain_water": "advise"})
    sit.rows = lambda sql, args=(): (
        conn.execute(sql, args).fetchall() if "brain_proposals" in sql else []
    )
    monkeypatch.setattr(O, "Situation", lambda c, now: sit)
    s = O.run(conn, sit.now, [ToyBrain()], lambda p: pytest.fail("advise must not send"))
    assert s["inbox"] == 2
    conn.execute(
        "UPDATE brain_proposals SET status = 'rejected', decided_at = %s WHERE title = 'Irrigate B3'",
        (sit.now,),
    )
    s = O.run(conn, sit.now, [ToyBrain()], lambda p: pytest.fail("advise must not send"))
    assert s["proposed"] == 1  # (you said no to B3: it isn't proposed again for 3 days)
    assert np.isclose(s["refreshed"], 1)


# --- M3: the Pest and Herd brains ------------------------------------------------------------


def test_the_pest_and_herd_handovers_stop_the_baselines_own_jobs():
    from coffwe.sim.livestock import BeeModel
    from coffwe.sim.management import BaselineManagement
    from coffwe.sim.rng import stream

    m = BaselineManagement()
    m.pol = {"brain_pest": "act", "brain_pest_ready": True, "ipm": True}

    class Pests:
        trapping, traps = False, {}

    m.ipm(date(2027, 12, 4), None, Pests(), None, date(2030, 1, 1), 0.0, None)  # (a Saturday)
    assert m.ipm_log == []  # no sprays, no gleaning: the brain decides
    bees = BeeModel(stream(1, "bees"), date(2026, 11, 25))
    for c in bees.living():
        c.stores_kg = 5.0
    bees.pol = {
        "brain_herd": "act",
        "brain_herd_ready": True,
        "hive_round_day": 5,
        "sugar_feeding": True,
        "sugar_feed_below_kg": 9.0,
        "sugar_feed_kg": 0.5,
    }
    bees._keeper(date(2026, 11, 28), None, 0.0)  # (a Saturday)
    assert bees.harvests == [] and not getattr(bees, "feedings", [])


def test_beauveria_from_scouting_bordeaux_only_in_infection_weather_and_never_before_rain():
    from coffwe.brains.pest import PestBrain

    today = date(2027, 9, 14)
    est = {
        (f"crop:B{i}-{v}", k): (500.0, 50.0)
        for i in range(1, 11)
        for v in ("AR", "RB")
        for k in ("hanging_kg", "green_kg")
    }
    scouting = [
        ("B8", "AR", 0.20, 0.12, 40, 40)
    ]  # 20% of bushes rusty (grade 2+), 12% of berries bored
    sit = FakeSit(
        today, estimates=est, forecasts=dry_rain(today), rows={"plant_observations": scouting}
    )
    ps = {p.params.get("product"): p for p in PestBrain().propose(sit) if p.params["block"] == "B8"}
    assert ps["beauveria"].urgency == "urgent"  # (12% bored: over twice the 5% threshold)
    assert "bordeaux" not in ps  # (no infection weather: Bordeaux would be wasted)
    sit.alerts = [{"entity": "block:B8", "kind": "rust weather"}]
    assert any(p.params.get("product") == "bordeaux" for p in PestBrain().propose(sit))
    wet = FakeSit(
        today, estimates=est, forecasts=dry_rain(today, 12.0), rows={"plant_observations": scouting}
    )
    wet.alerts = sit.alerts
    assert not PestBrain().propose(wet)  # (it would wash off)


FakeSit.alerts = []


def test_the_copper_cap_sends_a_sixth_bordeaux_to_you():
    from coffwe.brains.pest import PestBrain

    today = date(2027, 9, 14)
    sprays = [("B8", "bordeaux", date(2027, m, 1)) for m in (2, 3, 4, 5)]
    sit = FakeSit(today, rows={"ipm_log": sprays})
    p = Proposal(
        "pest",
        "bordeaux",
        "Bordeaux B8",
        "",
        "act",
        {"action": "spray", "block": "B8", "product": "bordeaux"},
        datetime(2027, 9, 15, 7, tzinfo=IST),
        "spray:B8:bordeaux",
    )
    assert "copper" in PestBrain().limits(sit, p)  # (spray no. 5: ~25 kg copper sulphate a hectare)
    assert PestBrain().limits(FakeSit(today, rows={"ipm_log": sprays[:2]}), p) is None


def test_herd_feeds_short_hives_services_risky_machines_and_minds_the_pulper():
    from coffwe.brains.herd import HerdBrain

    today = date(2027, 12, 14)
    est = {("hive:HV-01", "stores_kg"): (0.25, 0.1), ("hive:HV-02", "stores_kg"): (2.0, 0.2)}
    fc = dry_rain(today) | {
        "hive_stores": [{"entity": "hive:HV-01", "day": today, "value": 0.1, "detail": {}}],
        "machine_failure": [
            {"entity": "asset:PULPER-01", "day": today, "value": 0.6, "detail": {}},
            {"entity": "asset:TILLER-01", "day": today, "value": 0.3, "detail": {}},
        ],
    }
    sit = FakeSit(
        today,
        policy={"sugar_feeding": False},
        estimates=est,
        forecasts=fc,
        rows={"bee_colonies": [("HV-01",), ("HV-02",)]},
    )
    ps = {p.title: p for p in HerdBrain().propose(sit)}
    feed = next(p for t, p in ps.items() if t.startswith("Feed HV-01"))
    assert feed.urgency == "urgent" and "no sugar feeding" in feed.outside_limits
    assert not any(t.startswith("Feed HV-02") for t in ps)
    pulper = ps["Service PULPER-01 tomorrow"]
    assert pulper.urgency == "urgent" and "needed this time of year" in pulper.outside_limits
    assert ps["Service TILLER-01 tomorrow"].outside_limits is None
    sit.alerts = [{"entity": "asset:PULPER-01", "kind": "broken down"}]
    sit._rows["entity_state"] = [("asset:PULPER-01", "faulty")]  # (and still faulty in the log)
    repair = next(p for p in HerdBrain().propose(sit) if p.title.startswith("Repair PULPER-01"))
    assert repair.outside_limits is None  # (a repair of a broken pulper goes ahead)
    assert repair.params["repair"] is True


def test_the_glean_order_is_a_checked_order():
    from coffwe.live.service import validate_order
    from coffwe.sim.controls import ORDERS

    assert "glean" in ORDERS
    validate_order({"action": "glean", "block": "B4"})
    with pytest.raises(ValueError):
        validate_order({"action": "glean"})


def test_in_december_last_seasons_blossom_does_not_count():
    """M4 found the Water brain treating last March's blossom (the crop now hanging) as this
    season's in December, and proposing dry-spell watering before the new blossom."""
    dec = date(2026, 12, 20)
    est = {(f"block:B{i}", "available_water"): (0.05, 0.02) for i in range(1, 11)}
    march = [(f"B{i}", "AR", date(2026, 3, 15)) for i in range(1, 11)]
    sit = FakeSit(dec, estimates=est, forecasts=dry_rain(dec), rows={"blossom_records": march})
    assert WaterBrain()._blossoms(sit) == {}
    assert not WaterBrain().dry_spell(sit)


def test_whole_day_orders_start_at_midnight():
    """M4: crews and irrigation timed 'tomorrow 06:00' were moved to the day after by the
    estate's rule for whole-day orders -- every crew ran a day late."""
    from coffwe.brains import orchestrator as O

    today = date(2027, 12, 14)
    est = {("crop:B4-AR", "ripe_kg"): (400.0, 50.0), ("crop:B4-AR", "overripe_kg"): (10.0, 5.0)}
    sit = FakeSit(
        today,
        estimates=est,
        forecasts=dry_rain(today),
        rows={"harvest_picks": [("AR", 20.0)], "FROM plants": [("B4", "AR", 2000)]},
    )
    for p in HarvestBrain().propose(sit):
        assert (p.start.hour, p.start.minute) == (0, 0) and p.start.date() == sit.tomorrow
    late = _p("water B2", "irrigate", "B2")
    late.start = late.start.replace(hour=6)
    O.settle(FakeSit(today), [late])
    assert late.start.hour == 0


def test_the_pest_brain_acts_on_the_borer_before_the_threshold():
    """M4: the borer grows fast and scouting looks back -- act at 70% of the threshold."""
    from coffwe.brains.pest import PestBrain

    today = date(2027, 9, 14)
    est = {
        (f"crop:B{i}-{v}", k): (500.0, 50.0)
        for i in range(1, 11)
        for v in ("AR", "RB")
        for k in ("hanging_kg", "green_kg")
    }
    for bored, expect in ((0.04, "act"), (0.03, None)):  # (past 3.5% acts; 3% waits)
        sit = FakeSit(
            today,
            estimates=est,
            forecasts=dry_rain(today),
            rows={"plant_observations": [("B8", "AR", 0.0, bored, 40, 40)]},
        )
        ps = [p for p in PestBrain().propose(sit) if p.params.get("product") == "beauveria"]
        assert (ps[0].urgency if ps else None) == expect


def test_a_morning_start_still_plans_that_evening():
    """M4: brains started at 10:00 caught up on last evening's plan -- and then skipped
    tonight's, taking the morning's run for it."""
    from datetime import datetime

    from coffwe.brains.runner import due_evening
    from coffwe.brains.situation import IST

    morning, evening = datetime(2027, 1, 5, 10, tzinfo=IST), datetime(2027, 1, 5, 19, tzinfo=IST)
    assert due_evening(morning) == date(2027, 1, 4)  # (the catch-up: last evening's)
    assert due_evening(evening) == date(2027, 1, 5)  # tonight's is still due


def test_the_pest_brain_falls_back_on_the_traps_where_nobody_scouted():
    """Seed 5151: the borer peaked in a block with no borer scouting that week."""
    from coffwe.brains.pest import PestBrain

    today = date(2027, 3, 20)
    est = {
        (f"crop:B{i}-{v}", k): (500.0, 50.0)
        for i in range(1, 11)
        for v in ("AR", "RB")
        for k in ("hanging_kg", "green_kg")
    }

    def beauveria(scouting, traps):
        sit = FakeSit(
            today,
            estimates=est,
            forecasts=dry_rain(today),
            rows={"plant_observations": scouting, "trap_counts": traps},
        )
        return {
            p.params["block"]: p
            for p in PestBrain().propose(sit)
            if p.params.get("product") == "beauveria"
        }

    trap = [("B10", today, 27.0)]  # 27 beetles a trap
    unscouted = beauveria([], trap)
    assert "B10" in unscouted and "traps are the best guide" in unscouted["B10"].evidence
    assert "B10" not in beauveria(
        [("B10", "AR", 0.0, 0.01, 40, 40)], trap
    )  # (well scouted, low: 27 isn't enough)
    assert "B10" in beauveria(
        [("B10", "AR", 0.0, 0.01, 40, 40)], [("B10", today, 31.0)]
    )  # (30+: act anyway)
    assert "B10" not in beauveria(
        [("B10", "AR", 0.0, 0.10, 3, 3)], []
    )  # (3 bushes: too few to act on)


def test_no_blossom_irrigation_on_new_years_eve():
    """M4: on 31 December the blossom deadline was read in the old year, so every block was
    'past 20 February' -- and got blossom irrigation on 1 January, two months early."""
    from coffwe.brains.water import WaterBrain

    eve = date(2026, 12, 31)
    sit = FakeSit(eve, estimates={}, forecasts=dry_rain(eve))
    assert not [p for p in WaterBrain().propose(sit) if p.rule == "blossom"]
    late = date(2027, 2, 21)  # (past Robusta's date, nothing blossomed: it still acts)
    sit = FakeSit(late, estimates={}, forecasts=dry_rain(late))
    assert [p for p in WaterBrain().propose(sit) if p.rule == "blossom"]


def test_a_clash_loser_frees_its_gang_and_waiting_proposals_dont_block_others():
    """M4 (seed 5151): sprays lost clashes to irrigation needing your OK -- and kept their field
    gangs, so no other block was sprayed for three weeks while the borer rose."""
    from datetime import datetime

    from coffwe.brains.core import Proposal
    from coffwe.brains.orchestrator import FIELD_GANGS_PER_DAY, settle
    from coffwe.brains.situation import IST

    today = date(2027, 3, 21)
    start = datetime(2027, 3, 22, 7, tzinfo=IST)

    def spray(block):
        return Proposal(
            brain="pest",
            rule="beauveria",
            urgency="act",
            title=f"Spray {block}",
            evidence="",
            params={"action": "spray", "block": block, "product": "beauveria"},
            start=start,
            key=f"spray:{block}",
            uses={"field_gang": 1},
        )

    def water(block):
        p = Proposal(
            brain="water",
            rule="dry_spell",
            urgency="act",
            title=f"Irrigate {block}",
            evidence="",
            params={"action": "irrigate", "block": block, "mm": 20},
            start=start.replace(hour=0),
            key=f"irrigate:{block}",
        )
        p.outside_limits = "your standing rule says no dry-season irrigation"
        return p

    blocks = [f"B{i}" for i in range(1, 11)]
    ps = [water(b) for b in ("B1", "B2", "B3")] + [spray(b) for b in blocks]
    out = settle(FakeSit(today), ps)
    sent = [p.params["block"] for p in out if p.params["action"] == "spray" and p.conflict is None]
    assert len(sent) == FIELD_GANGS_PER_DAY  # (every gang used...)
    assert all(p.conflict for p in out if p.params["action"] == "irrigate")  # (...the sprays won)


def test_a_picking_crew_doesnt_decide_a_spray_irrigation_clash():
    """M4 (seed 5151): a crew on the block won the clash and blocked the spray for five days."""
    from datetime import datetime

    from coffwe.brains.core import Proposal
    from coffwe.brains.orchestrator import settle
    from coffwe.brains.situation import IST

    start = datetime(2027, 3, 23, 0, tzinfo=IST)
    pick = Proposal(
        brain="harvest",
        rule="crews",
        urgency="urgent",
        title="Send 9 pickers to B10",
        evidence="",
        params={"action": "pick", "block": "B10", "pickers": 9},
        start=start,
        key="pick:B10",
    )
    spray = Proposal(
        brain="pest",
        rule="beauveria",
        urgency="act",
        title="Spray B10",
        evidence="",
        params={"action": "spray", "block": "B10", "product": "beauveria"},
        start=start.replace(hour=7),
        key="spray:B10",
        uses={"field_gang": 1},
    )
    water = Proposal(
        brain="water",
        rule="dry_spell",
        urgency="act",
        title="Irrigate B10",
        evidence="",
        params={"action": "irrigate", "block": "B10", "mm": 20},
        start=start,
        key="irrigate:B10",
    )
    water.outside_limits = "your standing rule says no dry-season irrigation"
    out = {p.key: p for p in settle(FakeSit(date(2027, 3, 22)), [pick, spray, water])}
    assert out["pick:B10"].conflict is None and out["spray:B10"].conflict is None
    assert out["irrigate:B10"].conflict  # (the spray, which can go ahead, wins)


def test_repairs_only_for_machines_still_broken_and_never_a_day_out_after():
    """M4: the twin's 'broken down' alert lingers a day after the repair; the brain's hurried
    repair then arrived for a working machine -- and the estate took it out for a day."""
    from datetime import datetime

    from coffwe.brains.herd import HerdBrain
    from coffwe.brains.situation import IST

    today = date(2027, 1, 15)
    alert = [{"entity": "asset:TILLER-01", "kind": "broken down"}]
    still = FakeSit(today, rows={"entity_state": [("asset:TILLER-01", "faulty")]})
    still.alerts, still.now = alert, datetime(2027, 1, 15, 19, tzinfo=IST)
    ps = [p for p in HerdBrain().propose(still) if p.params.get("asset") == "TILLER-01"]
    assert ps and ps[0].params.get("repair") is True
    fixed = FakeSit(today, rows={"entity_state": [("asset:TILLER-01", "operational")]})
    fixed.alerts, fixed.now = alert, still.now
    assert not [p for p in HerdBrain().propose(fixed) if p.params.get("asset") == "TILLER-01"]


def test_a_late_repair_order_leaves_a_working_machine_alone():
    from types import SimpleNamespace

    from coffwe.sim.estate import Estate

    est = Estate.__new__(Estate)
    m = SimpleNamespace(code="TILLER-01", status="operational", back_on=None)
    est.machines = SimpleNamespace(machines={"TILLER-01": m}, _event=lambda *a: None)
    est.day = date(2027, 1, 16)
    est.harvest = SimpleNamespace(ledger=None)
    out = est.execute({"action": "service", "asset": "TILLER-01", "repair": True})
    assert "already back" in out["note"] and m.status == "operational"
    out = est.execute({"action": "service", "asset": "TILLER-01"})  # (a real service still is one)
    assert m.status == "maintenance"


def test_a_brain_takes_over_only_once_it_has_the_estimates_it_needs(monkeypatch):
    """M4: a brain switched on with a cold twin sent no crews for three days."""
    from coffwe.brains import orchestrator as O
    from coffwe.brains.harvest import HarvestBrain

    today = date(2027, 1, 5)
    cold = FakeSit(today, policy={"brain_harvest": "act"})
    flips = []
    monkeypatch.setattr(O, "Situation", lambda c, now: cold)

    class Conn:
        def commit(self):
            pass

        def execute(self, *a):
            return type(
                "R", (), {"fetchone": lambda s: None, "fetchall": lambda s: [], "rowcount": 0}
            )()

    s = O.run(
        Conn(),
        cold.now,
        [HarvestBrain()],
        lambda p: pytest.fail("not ready: nothing sent"),
        set_ready=lambda b, r, why: flips.append((b, r)),
    )
    assert flips == [] and "harvest" in s["not_ready"]  # (already not ready: no flip; nothing sent)
    est = {
        (f"crop:B{i}-{v}", k): (100.0, 10.0)
        for i in range(1, 11)
        for v in ("AR", "RB")
        for k in ("ripe_kg", "overripe_kg")
    }
    warm = FakeSit(today, policy={"brain_harvest": "act"}, estimates=est)
    monkeypatch.setattr(O, "Situation", lambda c, now: warm)
    O.run(
        Conn(),
        warm.now,
        [HarvestBrain()],
        lambda p: {"id": 1},
        set_ready=lambda b, r, why: flips.append((b, r)),
    )
    assert flips == [("harvest", True)]


def test_the_baseline_keeps_an_area_until_its_brain_is_ready():
    """The estate hands its models a brain that's on but not ready as 'off'."""
    from coffwe.sim.controls import ControlBook
    from coffwe.sim.estate import Estate

    est = Estate(7, date(2026, 1, 1))
    t0 = est.now
    est.controls = ControlBook()
    est.controls.add("policy", {"brain_water": "act"}, t0, None, t0)
    est._begin_day()
    assert not est.manager.handed_over("water")  # (on, not ready: the baseline irrigates)
    est.controls.add("policy", {"brain_water_ready": True}, t0, None, t0)
    est._begin_day()
    assert est.manager.handed_over("water")


def test_a_machine_serviced_today_isnt_serviced_again_tomorrow():
    """M4: today's service isn't in the machine log till the day's books are written."""
    from coffwe.brains.herd import HerdBrain

    today = date(2027, 2, 3)
    fc = {"machine_failure": [{"entity": "asset:VALVE-B2", "day": today, "value": 0.3}]}
    sit = FakeSit(today, forecasts=fc)
    assert [p for p in HerdBrain().propose(sit) if p.params.get("asset") == "VALVE-B2"]
    sit.open_orders = [
        {
            "id": 1,
            "params": {"action": "service", "asset": "VALVE-B2"},
            "start": None,
            "status": "done",
        }
    ]
    assert not [p for p in HerdBrain().propose(sit) if p.params.get("asset") == "VALVE-B2"]
