"""The simulation run: step the estate through a season, write the results.

The simulation itself lives in `coffwe.sim.estate.Estate` (one hour at a time, the
same object the live service uses). A batch run steps it through every hour of
[start, start + days), then writes the Parquet ground truth and, optionally, the
events into Postgres.
"""

from datetime import date, datetime, time, timedelta
from pathlib import Path

import pandas as pd

from coffwe.estate_data import BLOCKS
from coffwe.sim import soil as soil_mod
from coffwe.sim.estate import EVENTS_START, IST_ZONE, SPINUP_START, Estate
from coffwe.sim.hydrology import water_frame
from coffwe.sim.truth import DEFAULT_ROOT, RunInfo, TruthStore, run_id_for
from coffwe.sim.wildlife import wildlife_frame

DEFAULT_DAYS = (date(2027, 5, 1) - SPINUP_START).days  # harvest + post-harvest work


def run(
    seed: int = 42,
    start: date = SPINUP_START,
    days: int = DEFAULT_DAYS,
    root: Path = DEFAULT_ROOT,
    write_db: bool = False,
    session_factory=None,  # defaults to the dev database (coffwe.db.base.SessionLocal)
    ipm: bool = True,  # False = counterfactual estate with no pest management at all
    policy: dict | None = None,  # standing rules from day one (M6: seasons run differently)
    fertilizer_scale: float | None = None,  # the default calendar's doses x this (M6)
    tag: str = "",  # added to the run id
) -> TruthStore:
    end = start + timedelta(days=days)
    run_id = run_id_for(seed, start, end) + ("" if ipm else "-noipm") + (f"-{tag}" if tag else "")
    store = TruthStore.create(root, run_id)

    estate = Estate(seed, start, ipm, end=end)
    t0 = datetime.combine(start, time(0), tzinfo=IST_ZONE)
    if policy:
        estate.controls.add("policy", dict(policy), t0, None, t0, "run variant")
    if fertilizer_scale is not None:
        from coffwe.sim.nutrients import DEFAULT_CALENDAR

        entries = [e | {"kg_per_ha": e["kg_per_ha"] * fertilizer_scale} for e in DEFAULT_CALENDAR]
        estate.controls.add("fertilizer_plan", {"entries": entries}, t0, None, t0, "run variant")
    for _ in range(days):
        estate.step_day()
    write_truth(estate, store, end)
    if write_db:
        store.db_counts = write_database(estate, end, session_factory)
    return store


def write_truth(estate: Estate, store: TruthStore, end: date) -> None:
    """Everything the estate recorded, as the run's Parquet ground truth."""
    seed, start = estate.seed, estate.start
    coffee, harvest, pests, plants = estate.coffee, estate.harvest, estate.pests, estate.plants
    manager, machines, organics = estate.manager, estate.machines, estate.organics
    cattle, bees, herd_rows = estate.cattle, estate.bees, estate.herd_rows
    coffee_rows, harvest_rows = estate.coffee_rows, estate.harvest_rows
    weather = estate.weather.frame_for(start, end)
    store.write("weather_hourly", weather)
    days = (end - start).days

    last_day = start + timedelta(days=days - 1)
    if not plants.weekly or plants.weekly[-1]["day"] != last_day:
        plants.snapshot(last_day)  # the run's final state, whatever weekday it ends on

    block_frame = soil_mod.to_frame(weather.index, estate.block_hours)
    store.write("block_hourly", block_frame)
    # Truth for the gauges and corridor sensors (Phase 3): streams, reservoir, wildlife.
    store.write("water_hourly", water_frame(estate.water_hours, weather.index))
    wildlife = wildlife_frame(estate.wildlife_hours, weather.index)
    elephant_visits = estate.wildlife.visits
    store.write("wildlife_hourly", wildlife)
    store.write("coffee_daily", pd.DataFrame(coffee_rows).set_index("date").round(3))
    store.write("plant_weekly", plants.weekly_frame())
    datasets = [
        "weather_hourly",
        "block_hourly",
        "water_hourly",
        "wildlife_hourly",
        "coffee_daily",
        "plant_weekly",
    ]
    batch_log = [
        {k: v for k, v in vars(b).items() if k != "picks"} | {"pickers": len(b.picks)}
        for b in harvest.batches
    ]
    pick_log = [
        {"harvested_on": b.harvested_on, "batch_code": b.code, "worker_code": w, "kg": kg}
        for b in harvest.batches
        for w, kg in b.picks
    ]
    movement_log = [vars(m) for m in harvest.ledger.movements]
    worker_rows, entity_rows = estate.worker_rows, estate.entity_rows
    livestock_logs = []
    if cattle is not None and bees is not None:
        colony_log = [
            {k: v for k, v in vars(c).items() if k != "old_queens"} for c in bees.colonies
        ]
        livestock_logs = [
            ("milkings", cattle.milkings, "day"),
            ("cattle_health_events", cattle.health, "day"),
            ("cattle_breeding_events", cattle.breeding, "day"),
            ("herd_daily", herd_rows, "date"),
            ("hive_daily", bees.daily, "day"),
            ("honey_harvests", bees.harvests, "day"),
            ("bee_colonies", colony_log, "established_on"),
            ("entity_daily", entity_rows, "day"),
        ]
    for name, log, key in (
        ("coffee_blossoms", coffee.blossom_log, "opened_on"),
        ("irrigation_log", manager.log, "date"),
        ("harvest_daily", harvest_rows, "date"),
        ("harvest_batches", batch_log, "harvested_on"),
        ("harvest_picks", pick_log, "harvested_on"),
        ("inventory_movements", movement_log, "day"),
        ("pest_daily", pests.daily, "day"),
        ("trap_counts", pests.trap_counts, "day"),
        ("ipm_log", manager.ipm_log, "day"),
        ("scout_detections", estate.fleet.detections, "measured_at"),
        ("asset_daily", machines.daily, "day"),
        ("asset_events", machines.events, "day"),
        ("organics_log", organics.log, "day"),
        ("elephant_visits", elephant_visits, "start"),
        ("plant_events", plants.events, "day"),
        ("scouting_log", plants.scouting, "day"),
        ("worker_daily", worker_rows, "day"),
        ("nutrient_weekly", estate.nutrient_rows, "day"),
        ("soil_tests", estate.nutrients.tests, "day"),
        ("fertilizer_log", estate.nutrients.log, "day"),
        ("blossom_diary", estate.crop_records.blossoms, "day"),
        ("crop_counts", estate.crop_records.counts, "day"),
        ("ripeness_scouting", estate.crop_records.ripeness, "day"),
        ("picking_register", estate.crop_records.register, "day"),
        ("hive_inspections", estate.hive_inspections.records, "day"),
        ("weather_register", estate.crop_records.weather, "day"),
        ("produce_lots", estate.produce.rows(), "day"),
        ("regional_forecast", [f | {"day": f["issued_on"]} for f in estate.forecast.issued], "day"),
        ("hive_feedings", getattr(estate.bees, "feedings", []) if estate.bees else [], "day"),
        *livestock_logs,
    ):
        if log:
            frame = pd.DataFrame(log)
            frame.index = pd.DatetimeIndex(pd.to_datetime(frame.pop(key)), name=key)
            store.write(name, frame)
            datasets.append(name)

    store.write_info(
        RunInfo(
            run_id=store.run_dir.name,
            seed=seed,
            start=start.isoformat(),
            end=end.isoformat(),
            events_start=EVENTS_START.isoformat(),
            datasets=datasets,
        )
    )


def write_database(estate: Estate, end: date, session_factory=None) -> dict[str, int]:
    """Reseed Postgres and write the run's events into it (its "now" = the run's end)."""
    # Imported here so the simulator itself never needs a database to run.
    from coffwe.seed import seed as reseed
    from coffwe.seed import set_estate_clock
    from coffwe.sim.db import (
        write_crop_records,
        write_entity_states,
        write_events,
        write_hive_feedings,
        write_hive_inspections,
        write_livestock,
        write_m6_records,
        write_machines,
        write_produce,
        write_scout,
        write_soil_tests,
    )

    worker_rows, entity_rows = estate.worker_rows, estate.entity_rows
    if session_factory is None:
        from coffwe.db.base import SessionLocal as session_factory
    with session_factory() as session:
        reseed(session)  # baseline state the run started from (commits)
        counts = write_events(
            session, estate.harvest.batches, estate.harvest.ledger.movements, EVENTS_START
        )
        if estate.cattle is not None and estate.bees is not None:
            counts |= write_livestock(session, estate.cattle, estate.bees)
        counts |= write_machines(session, estate.machines, EVENTS_START)
        counts |= write_entity_states(
            session, estate.plants, worker_rows, entity_rows, EVENTS_START
        )
        counts |= write_soil_tests(session, estate.nutrients.tests, lambda d: d >= EVENTS_START)
        # (the diary and counts go back to the spin-up: this season's blossom and crop count)
        counts |= write_crop_records(session, estate.crop_records, lambda d: True)
        counts |= write_hive_inspections(session, estate.hive_inspections, lambda d: True)
        counts |= write_produce(session, estate.produce)
        counts |= write_hive_feedings(session, estate.bees, lambda d: d >= EVENTS_START)
        counts |= write_m6_records(session, estate, lambda d: d >= EVENTS_START)
        counts |= write_scout(session, estate, lambda d: d >= EVENTS_START, detections=True)
        set_estate_clock(session, datetime.combine(end, time(0, 0), tzinfo=IST_ZONE))
        session.commit()
    return counts


__all__ = ["BLOCKS", "DEFAULT_DAYS", "EVENTS_START", "SPINUP_START", "run"]
