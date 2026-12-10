"""Write a simulation run's events into the Phase 1 Postgres tables.

Only events on or after the run's events-start day are written: earlier days are the
seeded history (or simulator spin-up that the database should never see).

The simulator works with business codes ("B4", "AR", "W016", "DIESEL"); this module
is the one place that translates them into database ids.
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import insert, select, update
from sqlalchemy.orm import Session

from coffwe.db.models import (
    Asset,
    AssetEvent,
    BeeColony,
    Block,
    Cattle,
    CattleBreedingEvent,
    CattleHealthEvent,
    HarvestBatch,
    HarvestPick,
    Hive,
    HoneyHarvest,
    InventoryItem,
    InventoryMovement,
    LivestockGroup,
    Milking,
    NectarFlow,
    Queen,
    SoilTest,
    Species,
    Worker,
)
from coffwe.estate_data import BEEKEEPER_CODE
from coffwe.sim.climate import TIMEZONE
from coffwe.sim.harvest import Batch, Movement
from coffwe.sim.livestock import BeeModel, CattleModel
from coffwe.sim.machines import MachineModel

IST = ZoneInfo(TIMEZONE)
MOVEMENT_TIME = time(17, 0)  # the stores clerk writes up the day's ledger at 5 pm

# Older checkpoints called a requeened colony's queen "purchased"; the schema says "requeened".
QUEEN_ORIGIN = {"purchased": "requeened"}


def _close_reign(session: Session, colony_id: int, on: date) -> None:
    """A colony has one reigning queen: end the open reign (whatever date the books give
    for its start) on the day the new queen arrives."""
    session.execute(
        update(Queen)
        .where(Queen.colony_id == colony_id, Queen.replaced_on.is_(None), Queen.introduced_on < on)
        .values(replaced_on=on)
    )


def _codes(session: Session, model) -> dict[str, int]:
    return dict(session.execute(select(model.code, model.id)).all())


def write_events(
    session: Session, batches: list[Batch], movements: list[Movement], events_start: date
) -> dict[str, int]:
    blocks, species = _codes(session, Block), _codes(session, Species)
    workers, items = _codes(session, Worker), _codes(session, InventoryItem)

    batches = [b for b in batches if b.harvested_on >= events_start]
    batch_rows = [
        {
            "code": b.code,
            "block_id": blocks[b.block_code],
            "species_id": species[b.variety],
            "harvested_on": b.harvested_on,
            "cherry_kg": b.cherry_kg,
            "processing_method": b.method,
            "status": b.status,
            "output_kg": b.output_kg,
            "notes": f"over-ripe share {b.overripe_kg / b.field_kg:.0%}" if b.field_kg else None,
        }
        for b in batches
    ]
    if batch_rows:
        # RETURNING hands back the new ids, so picks can point at their batch.
        ids = session.execute(
            insert(HarvestBatch).returning(HarvestBatch.code, HarvestBatch.id), batch_rows
        ).all()
        batch_ids = dict(ids)
        pick_rows = [
            {"batch_id": batch_ids[b.code], "worker_id": workers[w], "cherry_kg": kg}
            for b in batches
            for w, kg in b.picks
        ]
        session.execute(insert(HarvestPick), pick_rows)
    else:
        pick_rows = []

    movement_rows = [
        {
            "item_id": items[m.item_code],
            "quantity": m.quantity,
            "reason": m.reason,
            "occurred_at": datetime.combine(m.day, MOVEMENT_TIME, tzinfo=IST),
            "block_id": blocks[m.block_code] if m.block_code else None,
            "notes": m.notes,
        }
        for m in movements
        if m.day >= events_start
    ]
    if movement_rows:
        session.execute(insert(InventoryMovement), movement_rows)
    return {
        "harvest_batches": len(batch_rows),
        "harvest_picks": len(pick_rows),
        "inventory_movements": len(movement_rows),
    }


def write_livestock(session: Session, cattle: CattleModel, bees: BeeModel) -> dict[str, int]:
    """Herd and apiary events. New calves and colonies are inserted; seeded colonies and
    queens that ended during the run are *updated* (closed off), not duplicated."""
    herd_group = session.scalar(select(LivestockGroup.id).where(LivestockGroup.code == "COWS"))
    keeper = session.scalar(select(Worker.id).where(Worker.code == BEEKEEPER_CODE))

    # --- calves born in the run (parents before offspring, so ids exist in order)
    calves = sorted((a for a in cattle.herd.values() if a.is_new), key=lambda a: a.born_on)
    animal_ids = _codes(session, Cattle)
    for a in calves:
        animal_ids[a.code] = session.scalar(
            insert(Cattle)
            .values(
                code=a.code,
                name=a.name,
                sex=a.sex,
                breed=a.breed,
                born_on=a.born_on,
                origin="born_on_estate",
                dam_id=animal_ids[a.dam_code],
                sire_id=animal_ids[a.sire_code],
                group_id=herd_group,
            )
            .returning(Cattle.id)
        )

    health_rows = [
        {
            "cattle_id": animal_ids[h["cattle_code"]],
            "occurred_on": h["day"],
            **{k: v for k, v in h.items() if k not in ("cattle_code", "day")},
        }
        for h in cattle.health
    ]
    breeding_rows = [
        {
            "cow_id": animal_ids[b["cow_code"]],
            "occurred_on": b["day"],
            "event_type": b["event_type"],
            "sire_id": animal_ids.get(b["sire_code"]),
            "calf_id": animal_ids.get(b["calf_code"]),
            "pregnant": b["pregnant"],
            "notes": b["notes"],
        }
        for b in cattle.breeding
    ]
    milking_rows = [
        {
            "cattle_id": animal_ids[m["cattle_code"]],
            "milked_on": m["day"],
            "session": m["session"],
            "litres": m["litres"],
            "fat_pct": m["fat_pct"],
            "milked_by_id": keeper,
        }
        for m in cattle.milkings
    ]
    for model, rows in (
        (CattleHealthEvent, health_rows),
        (CattleBreedingEvent, breeding_rows),
        (Milking, milking_rows),
    ):
        if rows:
            session.execute(insert(model), rows)

    # --- apiary
    hive_ids, flow_ids = _codes(session, Hive), _codes(session, NectarFlow)
    harvest_rows = [
        {
            "hive_id": hive_ids[h["hive_code"]],
            "flow_id": flow_ids.get(h["flow_code"]),
            "harvested_on": h["day"],
            "frames_extracted": h["frames_extracted"],
            "honey_kg": h["honey_kg"],
            "moisture_pct": h["moisture_pct"],
            "harvested_by_id": keeper,
        }
        for h in bees.harvests
    ]
    if harvest_rows:
        session.execute(insert(HoneyHarvest), harvest_rows)

    new_colonies = ended_colonies = new_queens = 0
    for c in bees.colonies:
        hive_id = hive_ids[c.hive_code]
        if c.is_new:
            colony_id = session.scalar(
                insert(BeeColony)
                .values(
                    hive_id=hive_id,
                    origin=c.origin,
                    established_on=c.established_on,
                    ended_on=c.ended_on,
                    end_reason=c.end_reason,
                )
                .returning(BeeColony.id)
            )
            new_colonies += 1
        else:
            colony_id = session.scalar(
                select(BeeColony.id).where(
                    BeeColony.hive_id == hive_id, BeeColony.established_on == c.established_on
                )
            )
            if c.ended_on:
                session.execute(
                    update(BeeColony)
                    .where(BeeColony.id == colony_id)
                    .values(ended_on=c.ended_on, end_reason=c.end_reason)
                )
                ended_colonies += 1
        # Queen reigns during the run: close the seeded queen's reign, add the new ones.
        reigns = [*c.old_queens, (c.queen_origin, c.queen_since, None)]
        for origin, since, until in reigns:
            existing = session.scalar(
                select(Queen.id).where(Queen.colony_id == colony_id, Queen.introduced_on == since)
            )
            if existing:
                if until:
                    session.execute(
                        update(Queen).where(Queen.id == existing).values(replaced_on=until)
                    )
            else:
                if until is None:  # a new reign: close whichever one is still open
                    _close_reign(session, colony_id, since)
                session.execute(
                    insert(Queen).values(
                        colony_id=colony_id,
                        origin=QUEEN_ORIGIN.get(origin, origin),
                        introduced_on=since,
                        replaced_on=until,
                    )
                )
                new_queens += 1
        occupied = c.ended_on is None
        session.execute(update(Hive).where(Hive.id == hive_id).values(super_count=int(occupied)))
    # Boxes whose only living colony ended during the run carry no super.
    living = {c.hive_code for c in bees.living()}
    for code, hid in hive_ids.items():
        if code not in living:
            session.execute(update(Hive).where(Hive.id == hid).values(super_count=0))

    return {
        "new_calves": len(calves),
        "cattle_health_events": len(health_rows),
        "cattle_breeding_events": len(breeding_rows),
        "milkings": len(milking_rows),
        "honey_harvests": len(harvest_rows),
        "new_colonies": new_colonies,
        "ended_colonies": ended_colonies,
        "new_queens": new_queens,
    }


def write_machines(session: Session, machines: MachineModel, events_start: date) -> dict[str, int]:
    """The maintenance log from events_start, plus every asset's status at the run's end."""
    asset_ids = _codes(session, Asset)
    rows = [
        {
            "asset_id": asset_ids[e["asset_code"]],
            "occurred_on": e["day"],
            "event_type": e["event_type"],
            "usage_since_service": e["usage_since_service"],
            "usage_unit": e["usage_unit"],
            "notes": e["notes"],
        }
        for e in machines.events
        if e["day"] >= events_start
    ]
    if rows:
        session.execute(insert(AssetEvent), rows)
    for code, m in machines.machines.items():
        session.execute(update(Asset).where(Asset.id == asset_ids[code]).values(status=m.status))
    return {"asset_events": len(rows)}


# --- entity-level state (Phase 4 M2) ---------------------------------------------------


def _midnight(day: date) -> datetime:
    return datetime.combine(day, time(0, 0), tzinfo=IST)


def write_entity_states(
    session: Session,
    plants,  # coffwe.sim.plants.PlantLayer
    worker_rows: list[dict],
    entity_rows: list[dict],
    events_start: date,
) -> dict[str, int]:
    """Plant snapshots, plant events, scouting records and daily entity status.

    Bulk-loaded with COPY (a million plant rows take seconds this way, minutes as INSERTs).
    Replaces whatever an earlier run left in these tables.
    """
    raw = session.connection().connection.driver_connection  # the psycopg connection
    with raw.cursor() as cur:
        cur.execute("TRUNCATE plant_state, plant_events, plant_observations, entity_state")
        return _copy_entity_states(
            cur, plants, worker_rows, entity_rows, lambda d: d >= events_start
        )


def _copy_entity_states(cur, plants, worker_rows, entity_rows, wanted) -> dict[str, int]:
    """COPY the plant snapshots / events / observations and entity rows whose day is wanted."""
    import json

    from coffwe.sim.entities import worker_entity_rows
    from coffwe.sim.plants import STATUS

    counts = {"plant_state": 0}
    with cur.copy(
        "COPY plant_state (time, tag, status, health, rust, defoliation, borer, cherry_kg,"
        " age_years) FROM STDIN"
    ) as copy:
        for snap in plants.weekly:
            if not wanted(snap["day"]):
                continue  # e.g. spin-up: the database never sees it
            t = _midnight(snap["day"])
            cols = zip(
                plants.tag,
                snap["status"],
                snap["health"],
                snap["rust"],
                snap["defoliation"],
                snap["borer"],
                snap["cherry_kg"],
                snap["age"],
                strict=True,
            )
            for tag, st, h, r, d, b, c, a in cols:
                copy.write_row(
                    (
                        t,
                        tag,
                        STATUS[st],
                        round(float(h), 3),
                        round(float(r), 4),
                        round(float(d), 4),
                        round(float(b), 4),
                        round(float(c), 3),
                        round(float(a), 2),
                    )
                )
                counts["plant_state"] += 1

    events = [e for e in plants.events if wanted(e["day"])]
    with cur.copy("COPY plant_events (day, tag, event, cause) FROM STDIN") as copy:
        for e in events:
            copy.write_row((e["day"], e["tag"], e["event"], e["cause"]))
    counts["plant_events"] = len(events)

    obs = [o for o in plants.scouting if wanted(o["day"])]
    with cur.copy(
        "COPY plant_observations (day, tag, observer, seen, rust_class, bored_of_30) FROM STDIN"
    ) as copy:
        for o in obs:
            copy.write_row(
                (o["day"], o["tag"], o["observer"], o["seen"], o["rust_class"], o["bored_of_30"])
            )
    counts["plant_observations"] = len(obs)

    rows = [r for r in entity_rows + worker_entity_rows(worker_rows) if wanted(r["day"])]
    with cur.copy("COPY entity_state (time, entity, status, health, detail) FROM STDIN") as copy:
        for r in rows:
            copy.write_row(
                (
                    _midnight(r["day"]),
                    r["entity"],
                    r["status"],
                    r["health"],
                    json.dumps(r["detail"]),
                )
            )
    counts["entity_state"] = len(rows)
    return counts


def write_soil_tests(session: Session, tests: list[dict], wanted) -> dict[str, int]:
    blocks = _codes(session, Block)
    rows = [
        {
            "tested_on": t["day"],
            "block_id": blocks[t["block_code"]],
            "n_kg_ha": t["n_kg_ha"],
            "p_kg_ha": t["p_kg_ha"],
            "k_kg_ha": t["k_kg_ha"],
            "ph": t["ph"],
            "reason": t["by"],
        }
        for t in tests
        if wanted(t["day"])
    ]
    if rows:
        session.execute(insert(SoilTest), rows)
    return {"soil_tests": len(rows)}


CROP_RECORDS = (  # (CropRecords list, model, date column, value columns)
    ("blossoms", "BlossomRecord", "opened_on", ("shower_mm", "opened_pct")),
    ("counts", "CropCount", "counted_on", ("bushes", "berries_per_bush", "est_kg_per_bush")),
    ("ripeness", "RipenessCount", "scouted_on", ("green", "ripe", "overripe")),
    ("register", "PickingRegister", "picked_on", ("bushes_covered", "picked_kg")),
    ("weather", "WeatherRegister", "day", ("rain_mm", "tmin_c", "tmax_c", "tmean_c")),
)


def write_crop_records(session: Session, records, wanted) -> dict[str, int]:
    """The blossom diary, crop counts, ripeness scouting and picking register."""
    from coffwe.db import models

    if records is None:
        return {}
    blocks = _codes(session, Block)
    counts = {}
    for attr, model_name, date_col, cols in CROP_RECORDS:
        model = getattr(models, model_name)
        rows = [
            (
                {date_col: r["day"], "block_id": blocks[r["block_code"]], "variety": r["variety"]}
                if "block_code" in r
                else {date_col: r["day"]}
            )
            | {c: r[c] for c in cols}
            for r in getattr(records, attr)
            if wanted(r["day"])
        ]
        if rows:
            session.execute(insert(model), rows)
        counts[model.__tablename__] = len(rows)
    return counts


def write_hive_inspections(session: Session, inspections, wanted) -> dict[str, int]:
    from coffwe.db.models import Hive, HiveInspection

    if inspections is None:
        return {}
    hives = dict(session.execute(select(Hive.code, Hive.id)).all())
    rows = [
        {
            "inspected_on": r["day"],
            "hive_id": hives[r["hive_code"]],
            "frames": r["frames"],
            "stores_kg": r["stores_kg"],
        }
        for r in inspections.records
        if wanted(r["day"]) and r["hive_code"] in hives
    ]
    if rows:
        session.execute(insert(HiveInspection), rows)
    return {"hive_inspections": len(rows)}


def write_sensor_jobs(session: Session, jobs: list[dict], day: date) -> dict[str, int]:
    """The technician's visits on `day` into the sensor maintenance log."""
    from coffwe.db.models import Sensor, SensorServiceLog, SensorStation
    from coffwe.sim.estate import IST_ZONE

    todays = [j for j in jobs if j["at"].astimezone(IST_ZONE).date() == day]
    if not todays:
        return {}
    stations = dict(session.execute(select(SensorStation.code, SensorStation.id)).all())
    sensors = dict(session.execute(select(Sensor.code, Sensor.id)).all())
    session.execute(
        insert(SensorServiceLog),
        [
            {
                "serviced_at": j["at"],
                "station_id": stations[j["station"]],
                "sensor_id": sensors.get(j.get("sensor")),
                "job": j["job"],
                "notes": j.get("note"),
            }
            for j in todays
        ],
    )
    return {"sensor_service_log": len(todays)}


def write_produce(session: Session, produce, wanted=None) -> dict[str, int]:
    """Pepper, areca and honey lots: new ones inserted, the rest brought up to date."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from coffwe.db.models import ProduceLot

    if produce is None:
        return {}
    rows = [
        {
            k: r[k]
            for k in (
                "code",
                "product",
                "source",
                "fresh_kg",
                "dry_kg",
                "stage",
                "stage_since",
                "site",
                "dispatched_on",
            )
        }
        | {"harvested_on": r["day"]}
        for r in produce.rows()
        if wanted is None or wanted(r)
    ]
    if rows:
        stmt = pg_insert(ProduceLot).values(rows)
        session.execute(
            stmt.on_conflict_do_update(
                index_elements=["code"],
                set_={
                    c: stmt.excluded[c]
                    for c in ("dry_kg", "stage", "stage_since", "site", "dispatched_on")
                },
            )
        )
    return {"produce_lots": len(rows)}


def write_hive_feedings(session: Session, bees, wanted) -> dict[str, int]:
    """The beekeeper's feeding log (sugar syrup, from your orders or the policy)."""
    from coffwe.db.models import Hive, HiveFeeding

    feedings = getattr(bees, "feedings", None) or [] if bees is not None else []
    hives = dict(session.execute(select(Hive.code, Hive.id)).all())
    rows = [
        {
            "fed_on": f["day"],
            "hive_id": hives[f["hive_code"]],
            "sugar_kg": f["sugar_kg"],
            "reason": f.get("reason"),
        }
        for f in feedings
        if wanted(f["day"]) and f["hive_code"] in hives
    ]
    if rows:
        session.execute(insert(HiveFeeding), rows)
    return {"hive_feedings": len(rows)}


def write_m6_records(session: Session, estate, wanted) -> dict[str, int]:
    """M6: the district forecast, the trap rounds and the IPM (spray) log -- records the
    twin's models read -- and the answer key, which only the scoreboard reads."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from coffwe.db.models import AnswerKey, RegionalForecastRecord, SprayRecord, TrapCount

    blocks = _codes(session, Block)
    counts = {}
    fc = getattr(estate, "forecast", None)
    rows = [
        {
            k: f[k]
            for k in (
                "issued_on",
                "target_day",
                "lead_days",
                "rain_mm",
                "rain_chance",
                "tmax_c",
                "tmin_c",
                "rh_pct",
                "wind_ms",
            )
        }
        for f in (fc.issued if fc is not None else [])
        if wanted(f["issued_on"])
    ]
    for model, data, key in (
        (RegionalForecastRecord, rows, "regional_forecasts"),
        (
            TrapCount,
            [
                {
                    "counted_on": _day(t["day"]),
                    "block_id": blocks[t["block_code"]],
                    "traps": int(t["traps"]),
                    "catch": int(t["catch"]),
                }
                for t in estate.pests.trap_counts
                if wanted(_day(t["day"]))
            ],
            "trap_counts",
        ),
        (
            SprayRecord,
            [
                {
                    "done_on": _day(x["day"]),
                    "block_id": blocks[x["block_code"]],
                    "action": str(x["action"]),
                    "scouted": x.get("scouted"),
                }
                for x in estate.manager.ipm_log
                if wanted(_day(x["day"])) and x.get("block_code") in blocks
            ],
            "ipm_log",
        ),
    ):
        if data:
            session.execute(insert(model), data)
        counts[key] = len(data)
    keys = [r for r in getattr(estate, "answer_key", []) if wanted(r["day"])]
    for i in range(0, len(keys), 5000):
        session.execute(pg_insert(AnswerKey).values(keys[i : i + 5000]).on_conflict_do_nothing())
    counts["answer_key_daily"] = len(keys)
    return counts


def write_scout(session: Session, estate, wanted, detections: bool = False) -> dict[str, int]:
    """M8: the truth behind each machine detection (scout_labels, the answer key); and, for a
    batch run that has no MQTT, the detections themselves as if they'd arrived (an hour on)."""
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from coffwe.db.models import PlantDetection, ScoutLabel

    fleet = getattr(estate, "fleet", None)
    rows = [d for d in (fleet.detections if fleet else []) if wanted(d["measured_at"].date())]
    labels = [
        {
            "device": d["device"],
            "seq": d["id"],
            "tag": d["true_tag"],
            "alive": d["true_alive"],
            "rust": d["true_rust"],
            "defoliation": d["true_defol"],
            "borer": d["true_borer"],
            "ripe_share": d["true_ripe_share"],
        }
        for d in rows
    ]
    for i in range(0, len(labels), 5000):
        session.execute(pg_insert(ScoutLabel).values(labels[i : i + 5000]).on_conflict_do_nothing())
    out = {"scout_labels": len(labels)}
    if detections:
        from coffwe.live.feed import SCOUT_FIELDS

        det = [
            {
                "device": d["device"],
                "seq": d["id"],
                "kind": d["kind"],
                "measured_at": d["measured_at"],
                "received_at": d["measured_at"] + timedelta(hours=1),
            }
            | {k: d.get(k) for k in SCOUT_FIELDS}
            for d in rows
        ]
        for i in range(0, len(det), 5000):
            session.execute(
                pg_insert(PlantDetection).values(det[i : i + 5000]).on_conflict_do_nothing()
            )
        out["plant_detections"] = len(det)
    return out


def _day(v) -> date:
    return v.date() if hasattr(v, "date") and callable(v.date) else v


# --- the live estate: one finished day at a time -----------------------------------------


class LiveWriter:
    """Writes each finished day of a live estate into Postgres, as it happens.

    Most of a day is new rows (picks, milkings, events, scouting, entity status). A few
    records *change* after they were written -- a harvest batch moves from received to
    pulped, dried, stored, dispatched; a colony ends; a queen is replaced; a machine
    breaks down -- so those are updated.
    """

    def __init__(self) -> None:
        self.batch_state: dict[str, tuple] = {}

    def remember(self, estate) -> None:
        """After writing the history in bulk: remember what the database now holds."""
        self.batch_state = {b.code: (b.status, b.output_kg) for b in estate.harvest.batches}

    def write_day(self, session: Session, estate, day: date) -> dict[str, int]:
        harvest = estate.harvest
        counts = write_events(
            session,
            [b for b in harvest.batches if b.harvested_on == day],
            [m for m in harvest.ledger.movements if m.day == day],
            day,
        )
        updated = 0
        for b in harvest.batches:
            now = (b.status, b.output_kg)
            if b.code in self.batch_state and self.batch_state[b.code] != now:
                session.execute(
                    update(HarvestBatch)
                    .where(HarvestBatch.code == b.code)
                    .values(status=b.status, output_kg=b.output_kg)
                )
                updated += 1
            self.batch_state[b.code] = now
        counts["batches_updated"] = updated
        if estate.cattle is not None and estate.bees is not None:
            counts |= write_livestock_day(session, estate.cattle, estate.bees, day)
        counts |= write_machines_day(session, estate.machines, day)
        if getattr(estate, "nutrients", None) is not None:
            counts |= write_soil_tests(session, estate.nutrients.tests, lambda d: d == day)
        counts |= write_crop_records(
            session, getattr(estate, "crop_records", None), lambda d: d == day
        )
        counts |= write_hive_inspections(
            session, getattr(estate, "hive_inspections", None), lambda d: d == day
        )
        counts |= write_sensor_jobs(session, getattr(estate, "sensor_jobs", None) or [], day)
        counts |= write_hive_feedings(session, estate.bees, lambda d: d == day)
        counts |= write_m6_records(session, estate, lambda d: d == day)
        counts |= write_scout(session, estate, lambda d: d == day)
        # lots harvested today, or that moved on today (dried, stored, dispatched)
        counts |= write_produce(
            session,
            getattr(estate, "produce", None),
            lambda r: r["day"] == day or r["stage_since"] == day,
        )
        raw = session.connection().connection.driver_connection
        with raw.cursor() as cur:
            counts |= _copy_entity_states(
                cur, estate.plants, estate.worker_rows, estate.entity_rows, lambda d: d == day
            )
        return counts


def write_machines_day(session: Session, machines: MachineModel, day: date) -> dict[str, int]:
    asset_ids = _codes(session, Asset)
    rows = [
        {
            "asset_id": asset_ids[e["asset_code"]],
            "occurred_on": e["day"],
            "event_type": e["event_type"],
            "usage_since_service": e["usage_since_service"],
            "usage_unit": e["usage_unit"],
            "notes": e["notes"],
        }
        for e in machines.events
        if e["day"] == day
    ]
    if rows:
        session.execute(insert(AssetEvent), rows)
    for code, m in machines.machines.items():
        session.execute(update(Asset).where(Asset.id == asset_ids[code]).values(status=m.status))
    return {"asset_events": len(rows)}


def write_livestock_day(
    session: Session, cattle: CattleModel, bees: BeeModel, day: date
) -> dict[str, int]:
    """One day of herd and apiary records (calves first, so their ids exist)."""
    herd_group = session.scalar(select(LivestockGroup.id).where(LivestockGroup.code == "COWS"))
    keeper = session.scalar(select(Worker.id).where(Worker.code == BEEKEEPER_CODE))
    animal_ids = _codes(session, Cattle)
    calves = sorted(
        (a for a in cattle.herd.values() if a.is_new and a.code not in animal_ids),
        key=lambda a: a.born_on,
    )
    for a in calves:
        animal_ids[a.code] = session.scalar(
            insert(Cattle)
            .values(
                code=a.code,
                name=a.name,
                sex=a.sex,
                breed=a.breed,
                born_on=a.born_on,
                origin="born_on_estate",
                dam_id=animal_ids[a.dam_code],
                sire_id=animal_ids[a.sire_code],
                group_id=herd_group,
            )
            .returning(Cattle.id)
        )
    health = [
        {
            "cattle_id": animal_ids[h["cattle_code"]],
            "occurred_on": h["day"],
            **{k: v for k, v in h.items() if k not in ("cattle_code", "day")},
        }
        for h in cattle.health
        if h["day"] == day
    ]
    breeding = [
        {
            "cow_id": animal_ids[b["cow_code"]],
            "occurred_on": b["day"],
            "event_type": b["event_type"],
            "sire_id": animal_ids.get(b["sire_code"]),
            "calf_id": animal_ids.get(b["calf_code"]),
            "pregnant": b["pregnant"],
            "notes": b["notes"],
        }
        for b in cattle.breeding
        if b["day"] == day
    ]
    milkings = [
        {
            "cattle_id": animal_ids[m["cattle_code"]],
            "milked_on": m["day"],
            "session": m["session"],
            "litres": m["litres"],
            "fat_pct": m["fat_pct"],
            "milked_by_id": keeper,
        }
        for m in cattle.milkings
        if m["day"] == day
    ]
    for model, rows in (
        (CattleHealthEvent, health),
        (CattleBreedingEvent, breeding),
        (Milking, milkings),
    ):
        if rows:
            session.execute(insert(model), rows)

    hive_ids, flow_ids = _codes(session, Hive), _codes(session, NectarFlow)
    honey = [
        {
            "hive_id": hive_ids[h["hive_code"]],
            "flow_id": flow_ids.get(h["flow_code"]),
            "harvested_on": h["day"],
            "frames_extracted": h["frames_extracted"],
            "honey_kg": h["honey_kg"],
            "moisture_pct": h["moisture_pct"],
            "harvested_by_id": keeper,
        }
        for h in bees.harvests
        if h["day"] == day
    ]
    if honey:
        session.execute(insert(HoneyHarvest), honey)
    for c in bees.colonies:
        hive_id = hive_ids[c.hive_code]
        colony_id = session.scalar(
            select(BeeColony.id).where(
                BeeColony.hive_id == hive_id, BeeColony.established_on == c.established_on
            )
        )
        if colony_id is None:  # a colony that arrived today (swarm, split, purchase)
            colony_id = session.scalar(
                insert(BeeColony)
                .values(
                    hive_id=hive_id,
                    origin=c.origin,
                    established_on=c.established_on,
                    ended_on=c.ended_on,
                    end_reason=c.end_reason,
                )
                .returning(BeeColony.id)
            )
        elif c.ended_on == day:
            session.execute(
                update(BeeColony)
                .where(BeeColony.id == colony_id)
                .values(ended_on=c.ended_on, end_reason=c.end_reason)
            )
        for origin, since, until in [*c.old_queens, (c.queen_origin, c.queen_since, None)]:
            existing = session.scalar(
                select(Queen.id).where(Queen.colony_id == colony_id, Queen.introduced_on == since)
            )
            if existing is None:
                if until is None:  # a new reign: close whichever one is still open
                    _close_reign(session, colony_id, since)
                session.execute(
                    insert(Queen).values(
                        colony_id=colony_id,
                        origin=QUEEN_ORIGIN.get(origin, origin),
                        introduced_on=since,
                        replaced_on=until,
                    )
                )
            elif until == day:
                session.execute(update(Queen).where(Queen.id == existing).values(replaced_on=until))
    living = {c.hive_code for c in bees.living()}
    for code, hid in hive_ids.items():
        session.execute(update(Hive).where(Hive.id == hid).values(super_count=int(code in living)))
    return {
        "milkings": len(milkings),
        "cattle_health_events": len(health),
        "honey_harvests": len(honey),
        "new_calves": len(calves),
    }
