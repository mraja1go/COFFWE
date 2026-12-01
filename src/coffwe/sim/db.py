"""Write a simulation run's events into the Phase 1 Postgres tables.

Only events on or after the run's events-start day are written: earlier days are the
seeded history (or simulator spin-up that the database should never see).

The simulator works with business codes ("B4", "AR", "W016", "DIESEL"); this module
is the one place that translates them into database ids.
"""

from datetime import date, datetime, time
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
                session.execute(
                    insert(Queen).values(
                        colony_id=colony_id, origin=origin, introduced_on=since, replaced_on=until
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
    import json

    from coffwe.sim.entities import worker_entity_rows

    raw = session.connection().connection.driver_connection  # the psycopg connection
    counts = {}
    with raw.cursor() as cur:
        cur.execute("TRUNCATE plant_state, plant_events, plant_observations, entity_state")

        n = 0
        with cur.copy(
            "COPY plant_state (time, tag, status, health, rust, defoliation, borer, cherry_kg,"
            " age_years) FROM STDIN"
        ) as copy:
            from coffwe.sim.plants import STATUS

            for snap in plants.weekly:
                if snap["day"] < events_start:
                    continue  # spin-up: the database never sees it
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
                    n += 1
        counts["plant_state"] = n

        events = [e for e in plants.events if e["day"] >= events_start]
        with cur.copy("COPY plant_events (day, tag, event, cause) FROM STDIN") as copy:
            for e in events:
                copy.write_row((e["day"], e["tag"], e["event"], e["cause"]))
        counts["plant_events"] = len(events)

        obs = [o for o in plants.scouting if o["day"] >= events_start]
        with cur.copy(
            "COPY plant_observations (day, tag, observer, seen, rust_class, bored_of_30) FROM STDIN"
        ) as copy:
            for o in obs:
                copy.write_row(
                    (
                        o["day"],
                        o["tag"],
                        o["observer"],
                        o["seen"],
                        o["rust_class"],
                        o["bored_of_30"],
                    )
                )
        counts["plant_observations"] = len(obs)

        rows = [
            r for r in entity_rows + worker_entity_rows(worker_rows) if r["day"] >= events_start
        ]
        with cur.copy(
            "COPY entity_state (time, entity, status, health, detail) FROM STDIN"
        ) as copy:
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
