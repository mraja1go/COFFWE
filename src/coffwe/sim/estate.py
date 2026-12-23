"""The estate as a steppable object: the same simulation, one hour at a time.

Phase 2 ran a whole season in one loop. A *living* estate can't: it must never compute
past "now", because tomorrow depends on what you decide today (and on the weather you
might change). So the simulation lives in an `Estate` object:

    estate = Estate(seed=42)
    estate.step_hour()            # one hour: weather -> soil and microclimate per block
    estate.step_day()             # the rest of the current day
    estate.now                    # the next hour it will simulate (IST)

Within a day:
    hour 0, before anything: which machines work today, today's irrigation plan
    every hour:             the hour's weather -> soil + microclimate for every block
    after hour 23:          coffee, picking and processing, pests, every plant, the IPM
                            response, livestock, organics, field work, machine wear,
                            fuel and spares, reorders -- in the same order as before

The batch run (`engine.run`) is now just "step every hour of the season, then write
the results", so batch and live are the same simulation by construction; a regression
test checks the batch output is byte-for-byte what it was before this refactor.

An Estate pickles cleanly (numpy random generators included), which is how the live
service checkpoints: pickle at the end of each day, unpickle to resume exactly.
"""

from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from coffwe.estate_data import BLOCKS
from coffwe.sim import soil as soil_mod
from coffwe.sim.coffee import CoffeeModel
from coffwe.sim.controls import DAY_ORDERS, ControlBook
from coffwe.sim.croprecords import CropRecords
from coffwe.sim.entities import agent_worker_row, entity_days, worker_days
from coffwe.sim.forecast import RegionalForecast
from coffwe.sim.harvest import HarvestModel
from coffwe.sim.hydrology import WaterModel
from coffwe.sim.inspections import HiveInspections
from coffwe.sim.livestock import BeeModel, CattleModel
from coffwe.sim.machines import (
    PICKUP_DAILY_KM,
    PICKUP_TRIP_KM,
    TILLER_HOURS_PER_PICKING_DAY,
    MachineModel,
)
from coffwe.sim.management import BaselineManagement
from coffwe.sim.nutrients import DEFAULT_CALENDAR, PRODUCTS, NutrientModel, due_entries
from coffwe.sim.organics import OrganicsModel
from coffwe.sim.pests import PestModel, rust_temperature_weight
from coffwe.sim.plants import SAPLING, PlantLayer
from coffwe.sim.policy import DEFAULTS as POLICY_DEFAULTS
from coffwe.sim.policy import effective as effective_policy
from coffwe.sim.produce import Produce
from coffwe.sim.rng import stream
from coffwe.sim.scouting import ScoutFleet
from coffwe.sim.weather import generate_weather_for_seed
from coffwe.sim.wildlife import WildlifeModel

# Physics spins up from New Year so the 2026 blossom showers and cherry development
# exist by harvest time; Postgres events begin the day after the seeded history ends.
SPINUP_START = date(2026, 1, 1)
EVENTS_START = date(2026, 11, 25)
BLOOM_DAYS = 4  # coffee flowers stay open (and full of nectar) ~3-4 days
GENSET_L_PER_HOUR = 2.5
PETROL_L_PER_HOUR = 0.6
IST_ZONE = ZoneInfo("Asia/Kolkata")
# Introduced outbreaks: which plants each can strike, and its default (radius m, severity)
OUTBREAKS: dict[str, tuple[tuple[str, ...], float, float]] = {
    "rust": (("AR", "RB"), 12.0, 0.4),  # leaf share rusted at the spot
    "borer": (("AR", "RB"), 20.0, 0.5),  # berry share bored at the spot
    "stem_borer": (("AR", "RB"), 15.0, 0.8),  # chance a bush near the spot is infested
    "quick_wilt": (("PP",), 10.0, 0.8),
    "koleroga": (("AN",), 15.0, 0.6),
    "drying_mould": ((), 0.0, 0.2),  # outturn lost by the batches drying on the yard
}
WEATHER_COLUMNS = (
    "rainfall",
    "air_temperature",
    "relative_humidity",
    "solar_radiation",
    "barometric_pressure",
    "wind_speed",
)


class WeatherFeed:
    """Hourly weather for the estate, one calendar year at a time.

    Each year's weather depends only on (seed, day) -- the generator chains years and
    smooths each New Year against the next year's first day, so the feed always keeps
    one year in hand. Given an `end` (batch runs), it produces exactly the batch
    weather for [start, end).
    """

    def __init__(self, seed: int, start: date, end: date | None = None) -> None:
        self.seed, self.start, self.end = seed, start, end
        self.frame: pd.DataFrame | None = None
        self._arrays: dict[str, np.ndarray] = {}
        self._ensure(start)

    def _ensure(self, day: date) -> None:
        if self.frame is not None and day < self._covered_until:
            return
        if self.end is not None:
            stop = self.end
        else:  # live: through the end of next year, so this year's New Year is smoothed
            stop = date(day.year + 2, 1, 1)
        self.frame = generate_weather_for_seed(self.start, stop, self.seed)
        self._arrays = {c: self.frame[c].to_numpy() for c in self.frame.columns}
        self._covered_until = stop if self.end is not None else date(day.year + 1, 1, 1)

    def hour(self, day: date, h: int) -> dict[str, float]:
        self._ensure(day)
        i = (day - self.start).days * 24 + h
        return {c: float(a[i]) for c, a in self._arrays.items()}

    def frame_for(self, start: date, end: date) -> pd.DataFrame:
        self._ensure(end - timedelta(days=1))
        i0, i1 = (start - self.start).days * 24, (end - self.start).days * 24
        return self.frame.iloc[i0:i1]


@dataclass
class DayContext:
    """What the start of a day decided, for the hours and the end of the day."""

    caps: dict
    plan: np.ndarray
    pol: dict = None  # the policy in force today
    pick_orders: dict = None  # block -> pickers you ordered there today


class Estate:
    controls: ControlBook | None = None  # (older checkpoints predate the book)
    agents = None  # the minute-by-minute working estate (live estate only; see agents.py)

    def __init__(
        self, seed: int = 42, start: date = SPINUP_START, ipm: bool = True, end: date | None = None
    ) -> None:
        self.seed, self.start, self.ipm = seed, start, ipm
        self.day = start  # the day being simulated
        self.hour = 0  # the next hour of it to simulate
        # (+8 days: the evening forecast looks a week past a batch run's end; weather
        # depends only on the seed and the calendar day, so the run's own days don't change)
        self.weather = WeatherFeed(seed, start, end + timedelta(days=8) if end else None)
        self.controls = ControlBook()  # your changes to weather, pests, policies, orders

        self.soil = soil_mod.SoilModel()
        self.coffee = CoffeeModel(stream(seed, "coffee"))
        self.harvest = HarvestModel(stream(seed, "harvest"), ledger_from=EVENTS_START)
        self.pests = PestModel(stream(seed, "pests"), self.coffee)
        self.plants = PlantLayer(stream(seed, "plants"), EVENTS_START)  # every bush, vine, tree
        self.fleet = ScoutFleet(seed, self.plants)  # the drone and rover (M8; off by default)
        self.plants.seed = seed  # (the plants' life-cycle stream: uprooting and replanting)
        self.manager = BaselineManagement(ipm_enabled=ipm)
        self.scouting = stream(seed, "scouting")  # sampling noise in the keeper's pest counts
        self.crop_records = CropRecords(seed)  # blossom diary, crop counts, ripeness, register
        self.hive_inspections = HiveInspections(seed)  # the beekeeper's weekly round
        self.produce = Produce(seed)  # pepper, areca and honey lots, and their stores
        self.forecast = RegionalForecast(seed)  # the district forecast, issued each evening
        self.answer_key: list[dict] = []  # the truth, day by day, for grading forecasts (M6)
        self.machines = MachineModel(stream(seed, "machines"))
        self.organics = OrganicsModel(self.harvest.ledger, ledger_from=EVENTS_START)
        self.workforce = stream(seed, "workforce")  # absences, field-work blocks
        self.water = WaterModel()  # streams and the reservoir
        self.nutrients = NutrientModel()  # soil N, P, K and pH per block
        self.nutrient_rows: list[dict] = []  # weekly truth of every block's soil
        self.wildlife = WildlifeModel(stream(seed, "wildlife"))  # the corridor's animals
        self.cattle: CattleModel | None = None
        self.bees: BeeModel | None = None

        # outputs (the batch run writes them all at the end; the live service drains them)
        self.block_hours: list[dict[str, np.ndarray]] = []
        self.coffee_rows: list[dict] = []
        self.harvest_rows: list[dict] = []
        self.herd_rows: list[dict] = []
        self.weather_hours: list[dict[str, float]] = []
        self.water_hours: list[dict] = []
        self.wildlife_hours: list[list[dict]] = []
        self.worker_rows: list[dict] = []  # each worker, each day: status, activity, location
        self.entity_rows: list[dict] = []  # each animal / hive / machine, each day

        self._ctx: DayContext | None = None
        self._day_hours: list[dict[str, np.ndarray]] = []
        self._day_weather: list[dict[str, float]] = []
        self._rain_hours: deque[float] = deque(maxlen=7 * 24)  # hourly rain, the last 7 days

    @property
    def now(self) -> datetime:
        """The start of the next hour this estate will simulate (IST)."""
        # (hour is briefly 24 between the day's last hour and the day's close: that is 00:00
        # tomorrow. M9 found the web app reading it at that moment and failing.)
        return datetime.combine(self.day, time(0), tzinfo=IST_ZONE) + timedelta(hours=self.hour)

    # --- stepping ----------------------------------------------------------------------

    def step_day(self) -> None:
        while True:
            self.step_hour()
            if self.hour == 0:
                return

    def step_until(self, t: datetime) -> int:
        """Simulate every hour that starts before `t`. Returns how many hours ran."""
        n = 0
        while self.now < t:
            self.step_hour()
            n += 1
        return n

    def step_hour(self) -> None:
        if self.hour == 0:
            self._begin_day()
        if self.controls is not None:
            for c in self.controls.pending("outbreak", self.now):
                self.controls.finish(c, **self.introduce(c.params))
            for c in self.controls.pending("order", self.now):
                if c.params["action"] not in DAY_ORDERS:
                    self.controls.finish(c, **self.execute(c.params))
        wx = self.weather.hour(self.day, self.hour)
        if self.controls is not None:  # nature's hand: sliders, scenarios, climate, calendar
            for mod in self.controls.weather(self.now):
                wx = mod.apply(wx, self.hour)
        self._day_weather.append(wx)
        self.weather_hours.append(wx)
        if getattr(self, "fleet", None) is None:  # (a checkpoint from before M8)
            self.fleet = ScoutFleet(self.seed, self.plants)
        mode = (
            self.manager.pol.get("scouting_mode", "people")
            if getattr(self.manager, "pol", None)
            else "people"
        )
        if self.controls is not None:  # broken cameras (a Nature control, M8)
            faults = {
                c.params["device"]: c.params["fault"]
                for c in self.controls.active(self.now, {"camera_fault"})
            }
            for code, dev in self.fleet.devices.items():
                dev.camera = faults.get(code, "ok")
        self.fleet.hour(self.now, wx, self.plants, self.plants._shade(), mode)
        hr = self.soil.step(
            rain=wx["rainfall"],
            air_temp=wx["air_temperature"],
            rh=wx["relative_humidity"],
            solar=wx["solar_radiation"],
            pressure=wx["barometric_pressure"],
            irrigation=self.manager.hourly(self._ctx.plan, self.hour),
        )
        self._day_hours.append(hr)
        self.block_hours.append(hr)
        self.water_hours.append(self.water.step_blocks(hr))
        self.wildlife_hours.append(self.wildlife.hour(pd.Timestamp(self.now)))
        if self.agents is not None:  # sixty minutes of people, cattle and vehicles at work
            self.agents.run_hour(self, self.now, wx)
        self.hour += 1
        if self.hour == 24:
            self._end_day()
            self.day += timedelta(days=1)
            self.hour = 0

    def _begin_day(self) -> None:
        day = self.day
        pol = effective_policy(self.controls, day) if self.controls else dict(POLICY_DEFAULTS)
        for area in ("water", "harvest", "pest", "herd"):
            # Phase 5: a brain takes over only once it is ready (the brains say so when the twin
            # has the estimates it needs); till then the baseline keeps doing that job
            if pol.get(f"brain_{area}", "off") != "off" and not pol.get(f"brain_{area}_ready"):
                pol = pol | {f"brain_{area}": "off"}
        for model in (self.manager, self.harvest, self.machines, self.bees):
            if model is not None:
                model.pol = pol  # the rules each decides by today
        self.plants.human_scouts = pol.get("scouting_mode", "people") != "machines"
        self.plants.pol = pol  # (dry-season irrigation decides out-of-season replanting)
        caps = self.machines.capabilities(day)  # which machines work today
        plan = self.manager.irrigation_for(day, self.coffee)
        extra, picks = self._dawn_orders(day, pol)
        plan = plan + extra
        if self.agents is not None:  # the manager sends the crews out at dawn
            yesterday_rain = (
                float(np.sum(list(self._rain_hours)[-24:])) if self._rain_hours else 0.0
            )
            crews = self.manager.plan_picking(day, self.coffee, self.harvest, yesterday_rain, picks)
            self.plants.picked_on = self.agents.picked_on
            self.agents.plan_day(self, day, crews, pol)
        # A failed pump or stuck valve means the planned irrigation simply doesn't happen.
        plan = plan * np.array([caps["irrigation"][b.code] for b in BLOCKS])
        self._ctx = DayContext(caps, plan, pol, picks)
        self.wildlife.begin_day(self.day)
        self._day_hours, self._day_weather = [], []

    def _answer_key(self, day: date, day_hours: list) -> list[dict]:
        """The truth the M6 scoreboard grades the twin's forecasts against, for one day:
        written to the database's answer key, which the twin never reads."""

        def today(rows: list[dict], key: str, when) -> list[dict]:
            out = []  # (today's rows are the last ones: scan back to yesterday)
            for r in reversed(rows):
                if r[key] != when:
                    break
                out.append(r)
            return out

        wx = self._day_weather
        t = [w["air_temperature"] for w in wx]
        rows = [
            ("estate", "rain_mm", sum(w["rainfall"] for w in wx)),
            ("estate", "tmax_c", max(t)),
            ("estate", "tmin_c", min(t)),
        ]
        sm = np.mean([hr["soil_moisture"] for hr in day_hours], axis=0)
        rows += [
            (f"block:{b.code}", "soil_moisture", v)
            for b, v in zip(self.soil.blocks, sm, strict=True)
        ]
        for r in today(self.coffee_rows, "date", pd.Timestamp(day)):
            u = f"crop:{r['block_code']}-{r['variety']}"
            rows += [
                (u, "ripened_kg", r["ripened_kg"]),
                (u, "ripe_kg", r["ripe_kg"] + r["overripe_kg"]),
            ]
        for r in today(self.pests.daily, "day", day):
            u = f"crop:{r['block_code']}-{r['variety']}"
            rows += [
                (u, "rust_incidence", r["rust_incidence"]),
                (u, "cbb_infestation", r["cbb_infestation"]),
            ]
        if self.bees is not None:
            rows += [
                (f"hive:{r['hive_code']}", "stores_kg", r["stores_kg"])
                for r in today(self.bees.daily, "day", day)
            ]
        rows += [
            (f"asset:{r['asset_code']}", "faulty", float(r["status"] == "faulty"))
            for r in today(self.machines.daily, "day", day)
        ]
        return [
            {"day": day, "entity": e, "attr": a, "value": round(float(v), 5)} for e, a, v in rows
        ]

    def _end_day(self) -> None:
        day, seed = self.day, self.seed
        coffee, harvest, pests, plants = self.coffee, self.harvest, self.pests, self.plants
        manager, machines, organics = self.manager, self.machines, self.organics
        caps, plan, day_hours = self._ctx.caps, self._ctx.plan, self._day_hours

        def daily(col: str, how=np.sum) -> np.ndarray:
            return how(np.array([hr[col] for hr in day_hours]), axis=0)

        rain = daily("rain_mm")
        manager.observe_rain(rain)
        for row in coffee.on_day(
            day,
            water_mm=rain + daily("irrigation_mm"),
            rain_mm=rain,
            tmean_c=daily("air_temperature", np.mean),
            water_stress=daily("water_stress", np.mean),
        ):
            self.coffee_rows.append({"date": pd.Timestamp(day), **row})

        # Harvest: the crew sees the day's weather; the drying yard feels it.
        mast_rain = float(np.sum([w["rainfall"] for w in self._day_weather]))
        mast_solar = float(np.mean([w["solar_radiation"] for w in self._day_weather]))
        self._rain_hours.extend(w["rainfall"] for w in self._day_weather)
        rain_hours = np.array(self._rain_hours)
        if self.agents is not None:  # what the pickers actually brought in, basket by basket
            harvest_rows = [
                harvest.book(day, unit, picks, over, coffee)
                for unit, picks, over in self.agents.close_day(self, day)
                if picks
            ]
        else:
            crews = manager.plan_picking(day, coffee, harvest, mast_rain, self._ctx.pick_orders)
            harvest_rows = harvest.pick_day(day, crews, coffee)
        today_harvest = []
        for row in harvest_rows:
            r = {"date": pd.Timestamp(day), **row}
            self.harvest_rows.append(r)
            today_harvest.append(r)
        if getattr(self, "crop_records", None) is None:  # (a checkpoint from before M4b)
            self.crop_records = CropRecords(seed)
        self.crop_records.on_day(day, coffee, today_harvest, self.agents, self.plants)
        self.crop_records.weather_day(day, self._day_weather)
        activity = harvest.process_day(day, mast_rain, mast_solar, caps)

        # Pests and disease, then the manager's IPM response (before reordering stock).
        today_coffee = self.coffee_rows[-len(coffee.units) :]
        leaf_wet = np.array([hr["leaf_wetness"] for hr in day_hours]) >= 50
        block_temp = np.array([hr["air_temperature"] for hr in day_hours])
        pests.on_day(
            day,
            coffee,
            tmean_c=block_temp.mean(axis=0),
            rust_wet_hours=(leaf_wet * rust_temperature_weight(block_temp)).sum(axis=0),
            rain_mm=mast_rain,
            fallen_kg={f"{r['block_code']}-{r['variety']}": r["fallen_kg"] for r in today_coffee},
            picked_kg={f"{r['block_code']}-{r['variety']}": r["picked_kg"] for r in today_harvest},
        )
        plants.on_day(
            day,
            {p.code: p for p in pests.units},
            today_coffee,
            water_stress=1 - daily("water_stress", np.mean),  # soil reports FAO-56 Ks (1 = none)
            soil_moisture=daily("soil_moisture", np.mean),
            rain_mm=mast_rain,
            rain_3d_mm=float(rain_hours[-72:].sum()),
            max_wind_ms=float(max(w["wind_speed"] for w in self._day_weather)),
            picked_blocks={r["block_code"] for r in today_harvest if r.get("picked_kg", 0) > 0},
        )
        for sp in getattr(plants, "planted_today", None) or []:  # seedlings from the stores
            self._use_stock(day, SAPLING.get(sp, "SAP-NATIVE"), 1, None, "gap filling")
        manager.ipm(day, coffee, pests, harvest.ledger, EVENTS_START, mast_rain, self.scouting)
        pol = self._ctx.pol or dict(POLICY_DEFAULTS)  # (a checkpoint from before policies)
        self._field_gang(day, pol)  # acts on what the scouts found today

        # Livestock takes over from the seeded history on EVENTS_START.
        if day == EVENTS_START:
            self.cattle = CattleModel(stream(seed, "cattle"), day)
            self.bees = BeeModel(stream(seed, "bees"), day)
        cattle, bees = self.cattle, self.bees
        if cattle is not None and bees is not None:
            cattle.on_day(day)
            self.herd_rows += [
                {
                    "date": pd.Timestamp(day),
                    "cattle_code": a.code,
                    "lactating": a.lactating,
                    "pregnant": a.pregnant,
                    "days_in_milk": a.days_in_milk(day) if a.lactating else 0,
                    "weight_kg": round(a.weight_kg, 1),
                    "in_treatment": bool(a.withdrawal_until and a.withdrawal_until >= day),
                }
                for a in cattle.herd.values()
            ]
            blooming = sum(
                1 for b in coffee.blossom_log if 0 <= (day - b["opened_on"]).days < BLOOM_DAYS
            ) / len(coffee.units)
            bees.on_day(day, mast_rain, min(blooming, 1.0), float(rain_hours.sum()))
            if getattr(self, "hive_inspections", None) is None:  # (checkpoints before M4c)
                self.hive_inspections = HiveInspections(seed)
            self.hive_inspections.on_day(day, bees)
        if getattr(self, "forecast", None) is None:  # (a checkpoint from before M6)
            self.forecast = RegionalForecast(seed)
        if getattr(self, "answer_key", None) is None:
            self.answer_key = []
        self.forecast.issue(day, self.weather)  # this evening's 1-7 day district forecast
        if getattr(self, "produce", None) is None:  # (a checkpoint from before M5c)
            self.produce = Produce(seed)
        self.produce.on_day(
            day, plants, bees.harvests if bees is not None else [], mast_rain, mast_solar
        )

        # The organic loop, routine field work, and machine wear from today's work.
        organics.on_day(day, list(cattle.herd.values()) if cattle else None, activity["pulped_kg"])
        manager.feed_blocks(day, coffee, organics)
        field_hours = manager.field_operations(day)
        sprays = [x for x in manager.ipm_log if x["day"] == day and x["action"] != "gleaning"]
        irrigated = [b.code for b, mm in zip(BLOCKS, plan, strict=True) if mm > 0]
        usage = {
            "PULPER-01": activity["pulped_kg"] / 500,  # ~500 kg cherry an hour
            "RECV-SCALE": activity["received_batches"],
            "POLY-01-CURTAIN": 2.0 if activity["drying_batches"] and mast_rain >= 2 else 0.0,
            "GENSET-01": caps["power_cut_hours"],
            "PUMP-01": 6.0 * len(irrigated),
            "PICKUP-01": (PICKUP_DAILY_KM if day.weekday() != 6 else 0.0)
            + (PICKUP_TRIP_KM if activity["dispatched"] else 0.0),
            "TILLER-01": TILLER_HOURS_PER_PICKING_DAY if today_harvest else 0.0,
            **{f"VALVE-{code}": 1.0 for code in irrigated},
            **{f"SPRAY-0{i % 3 + 1}": 1.0 for i, _ in enumerate(sprays)},
            **field_hours,
        }
        machines.on_day(day, usage)
        if day >= EVENTS_START:
            ledger = harvest.ledger
            fuel = [("DIESEL", caps["power_cut_hours"] * GENSET_L_PER_HOUR, "generator, power cut")]
            fuel += [
                ("PETROL-2T", h * PETROL_L_PER_HOUR, f"{code} field work")
                for code, h in field_hours.items()
            ]
            for item, qty, note in fuel:
                if qty > 0:
                    ledger.record(day, item, -qty, "used", notes=note)
            for spare_day, item, qty, asset in machines.spares_used:
                if spare_day == day:
                    ledger.record(day, item, -qty, "used", notes=f"repair of {asset}")
        manager.reorder(day, harvest.ledger, EVENTS_START)

        self._soil(day, daily("drainage_mm"), pol)

        # Who did what today, and how every animal, hive and machine is doing.
        next_day = day + timedelta(days=1)
        if self.agents is not None:  # what each worker actually did today
            self.worker_rows += [
                agent_worker_row(r, day)
                for r in self.agents.records
                if r["date"] == day.isoformat()
            ]
        else:
            self.worker_rows += worker_days(
                self.workforce,
                day,
                next_day,
                [b for b in harvest.batches if b.harvested_on == day],
                [s for s in plants.scouting if s["day"] == day],
                pol["weekly_day_off"],
            )
        self._last_stress = 1 - daily("water_stress", np.mean)  # for tomorrow's irrigation
        if cattle is not None and bees is not None:
            self.entity_rows += entity_days(
                [r for r in self.herd_rows if r["date"] == pd.Timestamp(day)],
                cattle.health,
                [r for r in bees.daily if r["day"] == day],
                bees.colonies,
                [r for r in machines.daily if r["day"] == day],
            )
        self.answer_key += self._answer_key(day, day_hours)  # (last: every model has written)

    # --- the soil: nutrients, the fertilizer calendar, the lab -----------------------------

    def _soil_model(self) -> NutrientModel:
        if getattr(self, "nutrients", None) is None:  # checkpoints from before soil fertility
            self.nutrients, self.nutrient_rows = NutrientModel(), []
        return self.nutrients

    def calendar(self, day: date | None = None) -> list[dict]:
        """The fertilizer calendar in force: your latest plan, else the estate's default."""
        t = datetime.combine(day or self.day, time(0), tzinfo=IST_ZONE)
        plans = [] if self.controls is None else self.controls.active(t, {"fertilizer_plan"})
        return plans[-1].params["entries"] if plans else DEFAULT_CALENDAR

    def _use_stock(self, day: date, item: str, kg: float, block: str | None, note: str) -> None:
        if day < EVENTS_START or kg <= 0:
            return  # spin-up: the estate's books start on EVENTS_START
        ledger = self.harvest.ledger
        if ledger.on_hand[item] < kg:  # a planned job: buy the shortfall first
            ledger.record(
                day, item, kg - ledger.on_hand[item], "purchase", notes=f"bought for: {note}"
            )
        ledger.record(day, item, -kg, "used", block_code=block, notes=note)

    def _soil(self, day: date, drainage_mm: np.ndarray, pol: dict) -> None:
        nm = self._soil_model()
        nm.step(day, drainage_mm)
        # the organic loop's own feeding (post-harvest vermicompost) counts too
        for r in self.organics.log:
            if r["day"] == day and r.get("vermicompost_kg"):
                i = next(n for n, b in enumerate(BLOCKS) if b.code == r["block_code"])
                kg_ha = r["vermicompost_kg"] / nm.ha[i]
                nm.apply(day, i, "VERMICOMPOST", kg_ha, "post-harvest compost")
        for e in due_entries(self.calendar(day), day, SPINUP_START.year):
            for i, b in enumerate(BLOCKS):
                kg = nm.apply(day, i, e["product"], float(e["kg_per_ha"]), e.get("why", "calendar"))
                self._use_stock(
                    day,
                    e["product"],
                    kg,
                    b.code,
                    f"{PRODUCTS[e['product']]['name']}: {e.get('why', 'calendar')}",
                )
        month = pol.get("soil_test_month", 3)
        if month and day.month == month and day.day <= 7 and day.weekday() == 0:  # first Monday
            if getattr(self, "lab_rng", None) is None:
                self.lab_rng = stream(self.seed, "soil-lab")
            for i in range(len(BLOCKS)):
                nm.soil_test(day, i, self.lab_rng, "yearly soil test")
        s = nm.sufficiency()
        index = {b.code: i for i, b in enumerate(BLOCKS)}
        self.coffee.nutrition = {
            u.code: float(np.sqrt(s[index[u.block.code]])) for u in self.coffee.units
        }
        k = nm.sufficiency_of("K")
        self.pests.k_factor = {
            p.code: 1 + 0.6 * (1 - float(k[index[p.block.code]])) for p in self.pests.units
        }
        self.plants.block_nutrition = s
        if day.weekday() == 6:
            self.nutrient_rows += nm.snapshot(day)

    # --- the manager's hand: policies and your orders --------------------------------------

    def _block_m3(self, mm: np.ndarray) -> float:
        return float(np.sum(mm / 1000 * self.water.area))

    def _dawn_orders(self, day: date, pol: dict) -> tuple[np.ndarray, dict]:
        """Extra irrigation today (dry-season policy + your orders, within what the reservoir
        can spare) and the picking crews you ordered."""
        extra = np.zeros(len(BLOCKS))
        index = {b.code: i for i, b in enumerate(BLOCKS)}
        if pol["dry_irrigation"] and getattr(self, "_last_stress", None) is not None:
            last = getattr(self, "_last_dry", None) or {}
            for i, b in enumerate(BLOCKS):
                gap = (day - last.get(b.code, date.min)).days
                if (
                    self._last_stress[i] > pol["dry_stress_threshold"]
                    and gap >= pol["dry_min_gap_days"]
                ):
                    extra[i] = pol["dry_irrigation_mm"]
                    last[b.code] = day
                    self.manager.log.append(
                        {"date": day, "block_code": b.code, "mm": extra[i], "reason": "dry season"}
                    )
            self._last_dry = last
        picks: dict[str, int] = {}
        orders = [] if self.controls is None else self.controls.due("order", day)
        for c in orders:
            a = c.params
            if a["action"] == "irrigate":
                extra[index[a["block"]]] += float(a.get("mm", 25))
            elif a["action"] == "pick":
                picks[a["block"]] = picks.get(a["block"], 0) + int(a.get("pickers", 10))
        if extra.any():  # the reservoir can only give what it holds above the reserve
            spare = max(self.water.volume - pol["reservoir_reserve_m3"], 0.0)
            need = self._block_m3(extra)
            if need > spare:
                extra *= spare / need
        for c in orders:
            a = c.params
            if a["action"] == "irrigate":
                self.controls.finish(c, mm=round(float(extra[index[a["block"]]]), 1))
            elif a["action"] == "pick":
                self.controls.finish(c, pickers=a.get("pickers", 10))
        return extra, picks

    def _plant_index(self, tag: str) -> int:
        if getattr(self, "_tag_index", None) is None:
            self._tag_index = {t: j for j, t in enumerate(self.plants.tag)}
        return self._tag_index[tag]

    def _field_gang(self, day: date, pol: dict) -> None:
        """Uproot stem-borer bushes and pull wilting vines the scouts found today."""
        for s in self.plants.scouting:
            if s["day"] != day:
                continue
            if (s["seen"] == "stem borer" and pol["stem_borer_uprooting"]) or (
                s["seen"] == "quick wilt" and pol["wilt_vine_removal"]
            ):
                j = self._plant_index(s["tag"])
                if self.plants.alive[j]:
                    self.plants._die(j, day, f"uprooted ({s['seen']})")
                    self.plants.uproot(j, day)

    def execute(self, a: dict) -> dict:
        """Carry out one of your orders now (the next simulated hour)."""
        day, action = self.day, a["action"]
        ledger = self.harvest.ledger
        if action == "spray":
            block, product = a["block"], a.get("product", "bordeaux")
            b = next(x for x in BLOCKS if x.code == block)
            acres = float(b.area_acres - b.buffer_acres)
            if product == "bordeaux":
                self.pests.spray_bordeaux(block)
                items = [("CU-SULPHATE", 2.0 * acres), ("LIME", 2.0 * acres)]
            elif product == "beauveria":
                self.pests.spray_beauveria(block, day)
                items = [("BEAUVERIA", 0.4 * acres)]
            else:
                raise ValueError(f"unknown spray {product!r}")
            for item, kg in items:
                if day >= EVENTS_START:
                    if ledger.on_hand[item] < kg:
                        ledger.record(
                            day,
                            item,
                            kg - ledger.on_hand[item],
                            "purchase",
                            notes=f"bought for your {product} order",
                        )
                    ledger.record(
                        day, item, -kg, "used", block_code=block, notes=f"{product} (your order)"
                    )
            self.manager.ipm_log.append(
                {"day": day, "block_code": block, "action": f"{product} (order)", "scouted": None}
            )
            return {"sprayed": block, "product": product}
        if action == "glean":  # Phase 5: the field gang collects a block's fallen berries
            season = day.year if day.month <= 6 else day.year + 1
            self.pests.glean(a["block"], season)
            self.manager.ipm_log.append(
                {"day": day, "block_code": a["block"], "action": "gleaning", "scouted": None}
            )
            return {"gleaned": a["block"]}
        if action == "service":
            m = self.machines.machines[a["asset"]]
            if a.get("repair") and m.status != "faulty":  # (a hurried repair that arrives after
                # the mechanic finished: nothing to do -- P5 M4 found such orders taking a
                # just-repaired machine out of action for another day, as a "service")
                return {"note": f"{m.code} is already back in service"}
            if m.status == "faulty":
                m.back_on = min(m.back_on or day, day + timedelta(days=1))
                self.machines._event(day, m, "repair", "repair expedited (your order)")
                return {"repair_done_by": str(m.back_on)}
            m.status, m.back_on = "maintenance", day + timedelta(days=1)
            self.machines._event(day, m, "maintenance", "service (your order)")
            return {"in_service_until": str(m.back_on)}
        if action == "hive":
            if self.bees is None:
                return {"note": "the apiary isn't being simulated yet"}
            col = next((c for c in self.bees.living() if c.hive_code == a["hive"]), None)
            if col is None:
                return {"note": f"{a['hive']} is empty"}
            what = a.get("do", "harvest")
            if what == "harvest":
                leave = (getattr(self.bees, "pol", None) or POLICY_DEFAULTS)["honey_leave_kg"]
                kg = round(max(col.stores_kg - leave, 0.0), 2)
                if kg <= 0:
                    return {"note": "nothing to take: the bees need what they have"}
                col.stores_kg = leave
                self.bees.last_harvest[col.hive_code] = day
                self.bees.harvests.append(
                    {
                        "day": day,
                        "hive_code": col.hive_code,
                        "flow_code": None,
                        "frames_extracted": max(1, int(kg / 0.8)),
                        "honey_kg": kg,
                        "moisture_pct": 21.0,
                        "harvested_by_code": "W008",
                    }
                )
                return {"honey_kg": kg}
            if what == "feed":
                kg = float(a.get("kg", 0.5))
                col.stores_kg += kg
                self.bees.feedings = getattr(self.bees, "feedings", [])
                self.bees.feedings.append(  # the beekeeper writes it in the hive book
                    {"day": day, "hive_code": col.hive_code, "sugar_kg": kg, "reason": "your order"}
                )
                return {"stores_kg": round(col.stores_kg, 2)}
            if what == "requeen":
                col.old_queens.append((col.queen_origin, col.queen_since, day))
                col.queen_origin, col.queen_since = "requeened", day  # (the schema's word)
                return {"new_queen": str(day)}
            raise ValueError(f"unknown hive job {what!r}")
        if action == "fertilize":
            nm, block, product = self._soil_model(), a["block"], a.get("product", "VERMICOMPOST")
            if product not in PRODUCTS:
                raise ValueError(f"unknown fertilizer {product!r}; one of {sorted(PRODUCTS)}")
            i = next(n for n, b in enumerate(BLOCKS) if b.code == block)
            kg = nm.apply(day, i, product, float(a.get("kg_per_ha", 100)), "your order")
            self._use_stock(day, product, kg, block, f"{PRODUCTS[product]['name']} (your order)")
            return {"applied_kg": round(kg, 1), "block": block, "product": product}
        if action == "sensor_service":  # the technician's visit, in the maintenance log
            if getattr(self, "sensor_jobs", None) is None:
                self.sensor_jobs = []
            job = {
                "at": self.now,
                "station": a["station"],
                "sensor": a.get("sensor"),
                "job": a["job"],
                "note": a.get("note", ""),
            }
            self.sensor_jobs.append(job)
            return {"job": a["job"], "station": a["station"]}
        if action == "soil_test":
            nm = self._soil_model()
            if getattr(self, "lab_rng", None) is None:
                self.lab_rng = stream(self.seed, "soil-lab")
            blocks = [b.code for b in BLOCKS] if a.get("block", "all") == "all" else [a["block"]]
            tests = [
                nm.soil_test(
                    day,
                    next(n for n, b in enumerate(BLOCKS) if b.code == c),
                    self.lab_rng,
                    "your order",
                )
                for c in blocks
            ]
            return {
                "tested": len(tests),
                "first": {k: v for k, v in tests[0].items() if k != "day"},
            }
        if action == "replant":
            pl = self.plants
            dead = [j for j in list(pl.died_on) if pl.block[j] == a["block"]]
            for j in dead:
                pl.replant(j, day, "gap filling (your order)")
            return {"replanted": len(dead)}
        raise ValueError(f"unknown order {action!r}")

    # --- nature's hand: introduced pests and diseases --------------------------------------

    def introduce(self, p: dict) -> dict:
        """Start an outbreak (see OUTBREAKS) in a block, at a spot or a random bush."""
        pest = p["pest"]
        if pest not in OUTBREAKS:
            raise ValueError(f"unknown outbreak {pest!r}; one of {sorted(OUTBREAKS)}")
        species, radius, severity = OUTBREAKS[pest]
        radius = float(p.get("radius_m", radius))
        severity = float(p.get("severity", severity))
        if pest == "drying_mould":
            drying = [b for b in self.harvest.batches if b.status == "drying"]
            for b in drying:
                b.quality_loss = max(getattr(b, "quality_loss", 0.0), severity)
            return {"batches": len(drying), "severity": severity}
        pl = self.plants
        idx = np.flatnonzero((pl.block == p["block"]) & np.isin(pl.species, species) & pl.alive)
        if len(idx) == 0:
            return {"plants": 0, "note": f"no living {'/'.join(species)} in {p['block']}"}
        if getattr(self, "outbreak_rng", None) is None:
            self.outbreak_rng = stream(self.seed, "outbreaks")
        if p.get("x") is None or p.get("y") is None:
            focus = int(self.outbreak_rng.choice(idx))  # a random bush is where it starts
            x, y = float(pl.x[focus]), float(pl.y[focus])
        else:
            x, y = float(p["x"]), float(p["y"])
        out = {"x": round(x, 1), "y": round(y, 1), "radius_m": radius, "severity": severity}
        if pest in ("rust", "borer"):  # the block model must agree: raise it by the same
            hit = 0
            for unit in sorted({f"{p['block']}-{v}" for v in pl.species[idx]}):
                res = pl.introduce(pest, pl.units[unit], x, y, radius, severity)
                hit += res["plants"]
                pu = self.pests.unit(unit)
                if pest == "rust":
                    pu.sporulating = min(1.0, pu.sporulating + res["mean_rise"])
                else:
                    inf = min(0.95, pu.infestation + res["mean_rise"])
                    pu.pressure = -float(np.log(1 - inf))
            return out | {"plants": hit}
        return out | pl.introduce(pest, idx, x, y, radius, severity)

    # --- living for a long time ----------------------------------------------------------

    def trim(self, before: date) -> None:
        """Forget output records from before `before` (they are safely in the database).

        Only logs that no model reads back are trimmed (checked module by module): the
        running harvest batches, blossom dates and today's rows stay. Without this, a
        live estate's memory -- and its checkpoint -- would grow forever.
        """

        def as_date(v) -> date:  # logs keep their day as a date, a datetime or a Timestamp
            return v.date() if isinstance(v, datetime) else v

        def keep(rows: list[dict], key: str) -> list[dict]:
            return [r for r in rows if as_date(r[key]) >= before]

        self.block_hours, self.water_hours, self.wildlife_hours = [], [], []
        self.weather_hours = []
        self.wildlife.visits = [v for v in self.wildlife.visits if v["start"].date() >= before]
        self.coffee_rows = keep(self.coffee_rows, "date")
        self.harvest_rows = keep(self.harvest_rows, "date")
        self.herd_rows = keep(self.herd_rows, "date")
        self.worker_rows = keep(self.worker_rows, "day")
        self.entity_rows = keep(self.entity_rows, "day")
        p = self.plants
        p.weekly = [s for s in p.weekly if s["day"] >= before]
        p.events, p.scouting = keep(p.events, "day"), keep(p.scouting, "day")
        self.pests.daily = keep(self.pests.daily, "day")
        self.pests.trap_counts = keep(self.pests.trap_counts, "day")
        self.manager.log = keep(self.manager.log, "date")
        self.manager.ipm_log = keep(self.manager.ipm_log, "day")
        self.forecast.issued = keep(self.forecast.issued, "issued_on")
        self.answer_key = keep(self.answer_key, "day")
        if getattr(self, "fleet", None) is not None:
            self.fleet.detections = keep(self.fleet.detections, "measured_at")
        m = self.machines
        m.daily, m.events = keep(m.daily, "day"), keep(m.events, "day")
        m.spares_used = [s for s in m.spares_used if s[0] >= before]
        self.organics.log = keep(self.organics.log, "day")
        ledger = self.harvest.ledger
        ledger.movements = [x for x in ledger.movements if x.day >= before]
        # finished batches (dispatched a while ago) are history now
        self.harvest.batches = [
            b for b in self.harvest.batches if not (b.dispatched_on and b.dispatched_on < before)
        ]
        if self.cattle is not None:
            c = self.cattle
            c.milkings, c.breeding = keep(c.milkings, "day"), keep(c.breeding, "day")
            c.health = keep(c.health, "day")
        if getattr(self, "nutrients", None) is not None:
            nm = self.nutrients
            nm.log, nm.tests = keep(nm.log, "day"), keep(nm.tests, "day")
            self.nutrient_rows = keep(self.nutrient_rows, "day")
        if self.bees is not None:
            self.bees.daily, self.bees.harvests = (
                keep(self.bees.daily, "day"),
                keep(self.bees.harvests, "day"),
            )
