"""ORM models for the COFFWE estate.

Structure: blocks, species, tagged plants, and the named sites everything else sits at.
Resources: workers, assets (machines/equipment), sensor stations + sensors, livestock.
Flows: inventory items + their movement ledger, harvest batches + per-picker picks.
"""

import enum
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    REAL,
    BigInteger,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from coffwe.db.base import Base


class Slope(enum.StrEnum):
    GENTLE = "gentle"
    STEEP = "steep"


class SpeciesCategory(enum.StrEnum):
    COFFEE = "coffee"
    INTERCROP = "intercrop"
    SHADE = "shade"


class PlantStatus(enum.StrEnum):
    ACTIVE = "active"
    DEAD = "dead"
    REMOVED = "removed"


def str_enum(enum_cls: type[enum.StrEnum], name: str) -> Enum:
    """A VARCHAR column + CHECK constraint, rather than a native Postgres ENUM type.

    Native ENUM types are awkward to change later (Alembic can't autogenerate adding
    a value). A CHECK constraint gives the same "only these values" guarantee and is
    trivial to alter in a migration. Stores the enum's *value* ("gentle"), not its
    Python name ("GENTLE").
    """
    return Enum(
        enum_cls,
        name=name,
        native_enum=False,
        create_constraint=True,
        length=20,
        values_callable=lambda cls: [member.value for member in cls],
    )


class Block(Base):
    __tablename__ = "blocks"
    __table_args__ = (
        CheckConstraint("area_acres > 0", name="area_positive"),
        CheckConstraint("buffer_acres >= 0 AND buffer_acres <= area_acres", name="buffer_range"),
        CheckConstraint("elevation_min_m <= elevation_max_m", name="elevation_range"),
        CheckConstraint("shade_pct BETWEEN 0 AND 100", name="shade_pct_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(10), unique=True)  # "B1" .. "B10"
    name: Mapped[str] = mapped_column(String(100))
    area_acres: Mapped[Decimal] = mapped_column(Numeric(5, 2))
    buffer_acres: Mapped[Decimal] = mapped_column(Numeric(5, 2), server_default="0")
    elevation_min_m: Mapped[int]
    elevation_max_m: Mapped[int]
    slope: Mapped[Slope] = mapped_column(str_enum(Slope, "slope"))
    soil: Mapped[str] = mapped_column(String(100))
    shade_pct: Mapped[int]
    notes: Mapped[str | None] = mapped_column(Text)

    plants: Mapped[list[Plant]] = relationship(back_populates="block")

    def __repr__(self) -> str:
        return f"<Block {self.code} {self.name!r}>"


class Species(Base):
    __tablename__ = "species"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(4), unique=True)  # tag code, e.g. "RB"
    common_name: Mapped[str] = mapped_column(String(100))
    scientific_name: Mapped[str] = mapped_column(String(100), unique=True)
    category: Mapped[SpeciesCategory] = mapped_column(str_enum(SpeciesCategory, "category"))

    plants: Mapped[list[Plant]] = relationship(back_populates="species")

    def __repr__(self) -> str:
        return f"<Species {self.code} {self.common_name!r}>"


class Plant(Base):
    """One physically tagged individual: a coffee bush, pepper vine, areca palm or tree."""

    __tablename__ = "plants"
    __table_args__ = (
        UniqueConstraint("block_id", "species_id", "sequence"),
        CheckConstraint("sequence > 0", name="sequence_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    # The label on the physical tag. Derivable from block + species + sequence, but
    # stored because it's how humans (and later the sensors/agents) refer to a plant.
    tag: Mapped[str] = mapped_column(String(16), unique=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    species_id: Mapped[int] = mapped_column(ForeignKey("species.id"), index=True)
    sequence: Mapped[int]
    status: Mapped[PlantStatus] = mapped_column(
        str_enum(PlantStatus, "status"), server_default=PlantStatus.ACTIVE.value
    )

    block: Mapped[Block] = relationship(back_populates="plants")
    species: Mapped[Species] = relationship(back_populates="plants")

    def __repr__(self) -> str:
        return f"<Plant {self.tag} {self.status}>"


# --- Sites -------------------------------------------------------------------------


class SiteKind(enum.StrEnum):
    BLOCK = "block"  # one site per cultivated block
    CORE = "core"  # estate-core facilities: processing, lab, nursery, sheds, housing
    WATER = "water"  # streams, check-dam/reservoir
    FOREST_EDGE = "forest_edge"  # corridor boundary facing the reserve forest


class Site(Base):
    """A named place on the estate -- the single answer to "where is it?"."""

    __tablename__ = "sites"
    __table_args__ = (
        # A block site must point at its block; no other kind of site may.
        CheckConstraint(
            "(kind = 'block') = (block_id IS NOT NULL)", name="block_kind_matches_block_id"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "B3", "LAB", "CORRIDOR"
    name: Mapped[str] = mapped_column(String(100))
    kind: Mapped[SiteKind] = mapped_column(str_enum(SiteKind, "kind"))
    block_id: Mapped[int | None] = mapped_column(ForeignKey("blocks.id"), unique=True)
    description: Mapped[str | None] = mapped_column(Text)

    block: Mapped[Block | None] = relationship()

    def __repr__(self) -> str:
        return f"<Site {self.code} {self.kind}>"


# --- Workers -----------------------------------------------------------------------


class EmploymentType(enum.StrEnum):
    PERMANENT = "permanent"
    SEASONAL = "seasonal"  # harvest-season contract, Nov-Feb


class WorkerRole(enum.StrEnum):
    MANAGER = "manager"
    SUPERVISOR = "supervisor"
    FIELD_WORKER = "field_worker"
    PICKER = "picker"
    PROCESSING_OPERATOR = "processing_operator"
    LAB_TECHNICIAN = "lab_technician"
    LIVESTOCK_KEEPER = "livestock_keeper"
    NURSERY_KEEPER = "nursery_keeper"
    MECHANIC = "mechanic"
    DRIVER = "driver"
    WATCHMAN = "watchman"


class Worker(Base):
    __tablename__ = "workers"
    __table_args__ = (
        CheckConstraint(
            "contract_ends_on IS NULL OR contract_ends_on >= hired_on", name="contract_dates"
        ),
        # Seasonal staff always have an end date; permanent staff never do.
        CheckConstraint(
            "(employment_type = 'seasonal') = (contract_ends_on IS NOT NULL)",
            name="seasonal_has_end_date",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(10), unique=True)  # "W001"
    full_name: Mapped[str] = mapped_column(String(100))
    employment_type: Mapped[EmploymentType] = mapped_column(
        str_enum(EmploymentType, "employment_type")
    )
    role: Mapped[WorkerRole] = mapped_column(str_enum(WorkerRole, "role"))
    housed_on_site: Mapped[bool] = mapped_column(server_default="false")
    hired_on: Mapped[date]
    contract_ends_on: Mapped[date | None]

    def __repr__(self) -> str:
        return f"<Worker {self.code} {self.full_name!r} {self.role}>"


# --- Assets ------------------------------------------------------------------------


class AssetType(enum.StrEnum):
    PROCESSING = "processing"
    DRYING = "drying"
    IRRIGATION = "irrigation"
    ENERGY = "energy"
    COMPOSTING = "composting"
    VEHICLE = "vehicle"
    TOOL = "tool"
    LAB_EQUIPMENT = "lab_equipment"


class AssetStatus(enum.StrEnum):
    OPERATIONAL = "operational"
    MAINTENANCE = "maintenance"
    FAULTY = "faulty"
    RETIRED = "retired"


class Asset(Base):
    """A machine, structure or piece of equipment the simulator can wear out or repair."""

    __tablename__ = "assets"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "PULPER-01"
    name: Mapped[str] = mapped_column(String(100))
    asset_type: Mapped[AssetType] = mapped_column(str_enum(AssetType, "asset_type"))
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id"), index=True)
    status: Mapped[AssetStatus] = mapped_column(
        str_enum(AssetStatus, "status"), server_default=AssetStatus.OPERATIONAL.value
    )
    # True for things the twin can command (Phase 8): dryer curtains, irrigation valves.
    actuatable: Mapped[bool] = mapped_column(server_default="false")
    commissioned_year: Mapped[int | None]
    notes: Mapped[str | None] = mapped_column(Text)

    site: Mapped[Site] = relationship()
    events: Mapped[list[AssetEvent]] = relationship(back_populates="asset")

    def __repr__(self) -> str:
        return f"<Asset {self.code} {self.status}>"


class AssetEventType(enum.StrEnum):
    FAILURE = "failure"
    REPAIR = "repair"  # back in service after a failure
    MAINTENANCE = "maintenance"  # planned service (resets wear)


class AssetEvent(Base):
    """The maintenance log: every failure, repair and planned service of an asset.

    usage_since_service records how worn the machine was at that moment (in its own
    unit: hours, cycles, km) -- the key feature for predicting the next failure.
    """

    __tablename__ = "asset_events"
    __table_args__ = (
        CheckConstraint(
            "usage_since_service IS NULL OR usage_since_service >= 0", name="usage_non_negative"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    asset_id: Mapped[int] = mapped_column(ForeignKey("assets.id"), index=True)
    occurred_on: Mapped[date]
    event_type: Mapped[AssetEventType] = mapped_column(str_enum(AssetEventType, "event_type"))
    usage_since_service: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    usage_unit: Mapped[str | None] = mapped_column(String(10))  # "h", "cycles", "km", "days"
    notes: Mapped[str | None] = mapped_column(Text)

    asset: Mapped[Asset] = relationship(back_populates="events")

    def __repr__(self) -> str:
        return f"<AssetEvent {self.event_type} asset={self.asset_id} on {self.occurred_on}>"


# --- Sensors -----------------------------------------------------------------------


class StationType(enum.StrEnum):
    WEATHER = "weather"  # estate-wide weather mast
    FIELD = "field"  # in-block soil + microclimate station
    PROCESS = "process"  # drying yard / processing
    WATER = "water"  # reservoir level, stream flow
    CORRIDOR = "corridor"  # motion/IR wildlife early warning


class StationStatus(enum.StrEnum):
    ONLINE = "online"
    OFFLINE = "offline"
    MAINTENANCE = "maintenance"


class SensorStation(Base):
    """A physical box on a pole: power, radio, and one or more sensors."""

    __tablename__ = "sensor_stations"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "FS-B3"
    name: Mapped[str] = mapped_column(String(100))
    station_type: Mapped[StationType] = mapped_column(str_enum(StationType, "station_type"))
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id"), index=True)
    status: Mapped[StationStatus] = mapped_column(
        str_enum(StationStatus, "status"), server_default=StationStatus.ONLINE.value
    )
    installed_on: Mapped[date]
    # Sim time of the station's last message (Phase 3 ingestion keeps this current).
    last_seen_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    site: Mapped[Site] = relationship()
    sensors: Mapped[list[Sensor]] = relationship(back_populates="station")

    def __repr__(self) -> str:
        return f"<SensorStation {self.code} {self.status}>"


class Sensor(Base):
    """One measuring element on a station. Phase 3 time-series readings point here."""

    __tablename__ = "sensors"
    __table_args__ = (
        UniqueConstraint("station_id", "measurement"),
        CheckConstraint(
            "valid_min IS NULL OR valid_max IS NULL OR valid_min < valid_max", name="valid_range"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True)  # "FS-B3-soil_moisture"
    station_id: Mapped[int] = mapped_column(ForeignKey("sensor_stations.id"), index=True)
    measurement: Mapped[str] = mapped_column(String(40))  # "soil_moisture"
    unit: Mapped[str] = mapped_column(String(10))  # "m3/m3", "degC", "mm"
    # Physically plausible range; readings outside it are faults, not weather.
    valid_min: Mapped[Decimal | None] = mapped_column(Numeric(10, 3))
    valid_max: Mapped[Decimal | None] = mapped_column(Numeric(10, 3))

    station: Mapped[SensorStation] = relationship(back_populates="sensors")

    def __repr__(self) -> str:
        return f"<Sensor {self.code} [{self.unit}]>"


# --- Time series (Phase 3, TimescaleDB) --------------------------------------------


class ReadingQuality(enum.StrEnum):
    OK = "ok"
    OUT_OF_RANGE = "out_of_range"  # outside the sensor's physical range: a fault, kept


class SensorReading(Base):
    """One observed reading. A TimescaleDB *hypertable*, chunked by measured_at.

    The primary key (sensor_id, measured_at) makes ingestion idempotent: a duplicate
    delivery or a replay hits the key and is ignored. Times are sim time: measured_at
    is the device's timestamp, received_at the estate clock when ingestion got it.
    """

    __tablename__ = "sensor_readings"
    __table_args__ = (
        CheckConstraint("received_at >= measured_at - interval '1 hour'", name="received_sane"),
    )

    sensor_id: Mapped[int] = mapped_column(ForeignKey("sensors.id"), primary_key=True)
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    value: Mapped[float]
    quality: Mapped[ReadingQuality] = mapped_column(
        str_enum(ReadingQuality, "quality"), server_default=ReadingQuality.OK.value
    )
    late: Mapped[bool] = mapped_column(server_default="false")  # arrived well after measured
    seq: Mapped[int | None]
    battery_v: Mapped[float | None]

    sensor: Mapped[Sensor] = relationship()


class StationStatusEvent(Base):
    """Every online/offline change a station reported (or its last-will reported for it)."""

    __tablename__ = "station_status_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    station_id: Mapped[int] = mapped_column(ForeignKey("sensor_stations.id"), index=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # sim time
    status: Mapped[StationStatus] = mapped_column(str_enum(StationStatus, "status"))

    station: Mapped[SensorStation] = relationship()


class IngestReject(Base):
    """Dead-letter queue: messages ingestion couldn't accept, kept for inspection."""

    __tablename__ = "ingest_rejects"

    id: Mapped[int] = mapped_column(primary_key=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    topic: Mapped[str] = mapped_column(String(200))
    payload: Mapped[str] = mapped_column(Text)
    error: Mapped[str] = mapped_column(Text)


# --- Livestock ---------------------------------------------------------------------


class AnimalType(enum.StrEnum):
    CATTLE = "cattle"
    POULTRY = "poultry"
    BEES = "bees"


class LivestockGroup(Base):
    """A herd, flock or apiary.

    Poultry is tracked only as a flock, so it carries a head_count. Cattle and bees are
    tracked individually (`cattle`, `hives`), so their count is derived from those rows
    and head_count must stay NULL -- a stored copy would drift out of sync.
    """

    __tablename__ = "livestock_groups"
    __table_args__ = (
        CheckConstraint("head_count >= 0", name="head_count_non_negative"),
        CheckConstraint(
            "(animal_type = 'poultry') = (head_count IS NOT NULL)"
            " AND (head_count IS NULL) = (count_unit IS NULL)",
            name="count_only_for_flock_tracked",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "COWS"
    name: Mapped[str] = mapped_column(String(100))
    animal_type: Mapped[AnimalType] = mapped_column(str_enum(AnimalType, "animal_type"))
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id"), index=True)
    head_count: Mapped[int | None]
    count_unit: Mapped[str | None] = mapped_column(String(10))  # "birds"
    purpose: Mapped[str | None] = mapped_column(Text)

    site: Mapped[Site] = relationship()
    cattle: Mapped[list[Cattle]] = relationship(back_populates="group")
    hives: Mapped[list[Hive]] = relationship(back_populates="group")

    def __repr__(self) -> str:
        return f"<LivestockGroup {self.code} {self.animal_type}>"


# --- Inventory ---------------------------------------------------------------------


class InventoryCategory(enum.StrEnum):
    FERTILIZER = "fertilizer"
    BIOCONTROL = "biocontrol"  # neem, Beauveria, Bordeaux, traps and lures
    PACKAGING = "packaging"
    FUEL = "fuel"
    SPARE_PART = "spare_part"
    PLANTING_MATERIAL = "planting_material"  # nursery saplings and cuttings
    FEED = "feed"


class MovementReason(enum.StrEnum):
    OPENING_BALANCE = "opening_balance"
    PURCHASE = "purchase"
    PRODUCED = "produced"  # made on-estate: vermicompost, biogas slurry, saplings
    USED = "used"
    SOLD = "sold"
    ADJUSTMENT = "adjustment"  # stock-take corrections, spoilage; either sign


class InventoryItem(Base):
    """A stock-keeping item. Its quantity on hand is SUM(movements.quantity)."""

    __tablename__ = "inventory_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "VERMICOMPOST"
    name: Mapped[str] = mapped_column(String(100))
    category: Mapped[InventoryCategory] = mapped_column(str_enum(InventoryCategory, "category"))
    unit: Mapped[str] = mapped_column(String(10))  # "kg", "L", "pcs"
    site_id: Mapped[int] = mapped_column(ForeignKey("sites.id"), index=True)  # stored at
    reorder_level: Mapped[Decimal | None] = mapped_column(Numeric(12, 3))

    site: Mapped[Site] = relationship()
    movements: Mapped[list[InventoryMovement]] = relationship(back_populates="item")

    def __repr__(self) -> str:
        return f"<InventoryItem {self.code} [{self.unit}]>"


class InventoryMovement(Base):
    """One append-only ledger line: stock in (+) or out (-). Never updated, only added."""

    __tablename__ = "inventory_movements"
    __table_args__ = (
        CheckConstraint("quantity <> 0", name="quantity_non_zero"),
        CheckConstraint(
            "(reason IN ('opening_balance', 'purchase', 'produced') AND quantity > 0)"
            " OR (reason IN ('used', 'sold') AND quantity < 0)"
            " OR reason = 'adjustment'",
            name="sign_matches_reason",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("inventory_items.id"), index=True)
    quantity: Mapped[Decimal] = mapped_column(Numeric(12, 3))  # signed, in the item's unit
    reason: Mapped[MovementReason] = mapped_column(str_enum(MovementReason, "reason"))
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # Where it was applied, when that's a block -- answers "how much compost did B3 get?"
    block_id: Mapped[int | None] = mapped_column(ForeignKey("blocks.id"), index=True)
    notes: Mapped[str | None] = mapped_column(Text)

    item: Mapped[InventoryItem] = relationship(back_populates="movements")
    block: Mapped[Block | None] = relationship()

    def __repr__(self) -> str:
        return f"<InventoryMovement {self.reason} {self.quantity:+}>"


# --- Harvest -----------------------------------------------------------------------


class ProcessingMethod(enum.StrEnum):
    WASHED = "washed"  # wet processing: pulper -> fermentation -> washing channel
    NATURAL = "natural"  # dry processing: whole cherry on beds / polyhouse dryer


class BatchStatus(enum.StrEnum):
    RECEIVED = "received"
    PROCESSING = "processing"
    DRYING = "drying"
    STORED = "stored"
    DISPATCHED = "dispatched"


class HarvestBatch(Base):
    """One traceable lot: a single crop, from a single block, picked on a single day.

    Usually coffee; pepper and areca batches use the same table (processing_method
    then stays NULL). Restricting species to crops is enforced in application code.
    """

    __tablename__ = "harvest_batches"
    __table_args__ = (
        UniqueConstraint("block_id", "species_id", "harvested_on"),
        CheckConstraint("cherry_kg > 0", name="cherry_kg_positive"),
        CheckConstraint(
            "output_kg IS NULL OR (output_kg > 0 AND output_kg <= cherry_kg)",
            name="output_within_cherry",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(30), unique=True)  # "HB-20261124-B4-AR"
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    species_id: Mapped[int] = mapped_column(ForeignKey("species.id"), index=True)
    harvested_on: Mapped[date]
    # Weighed at cherry receiving -- the official batch weight. The per-picker field
    # weights in harvest_picks may not sum to exactly this (spillage, sorting).
    cherry_kg: Mapped[Decimal] = mapped_column(Numeric(10, 2))
    processing_method: Mapped[ProcessingMethod | None] = mapped_column(
        str_enum(ProcessingMethod, "processing_method")
    )
    status: Mapped[BatchStatus] = mapped_column(
        str_enum(BatchStatus, "status"), server_default=BatchStatus.RECEIVED.value
    )
    output_kg: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))  # dried weight
    notes: Mapped[str | None] = mapped_column(Text)

    block: Mapped[Block] = relationship()
    species: Mapped[Species] = relationship()
    picks: Mapped[list[HarvestPick]] = relationship(back_populates="batch")

    def __repr__(self) -> str:
        return f"<HarvestBatch {self.code} {self.cherry_kg} kg {self.status}>"


class HarvestPick(Base):
    """How much one worker contributed to one batch (field weight, used for pay)."""

    __tablename__ = "harvest_picks"
    __table_args__ = (
        UniqueConstraint("batch_id", "worker_id"),
        CheckConstraint("cherry_kg > 0", name="cherry_kg_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    batch_id: Mapped[int] = mapped_column(ForeignKey("harvest_batches.id"), index=True)
    worker_id: Mapped[int] = mapped_column(ForeignKey("workers.id"), index=True)
    cherry_kg: Mapped[Decimal] = mapped_column(Numeric(8, 2))

    batch: Mapped[HarvestBatch] = relationship(back_populates="picks")
    worker: Mapped[Worker] = relationship()

    def __repr__(self) -> str:
        return f"<HarvestPick batch={self.batch_id} worker={self.worker_id} {self.cherry_kg} kg>"


# --- Cattle ------------------------------------------------------------------------


class Sex(enum.StrEnum):
    FEMALE = "female"
    MALE = "male"


class CattleBreed(enum.StrEnum):
    MALNAD_GIDDA = "malnad_gidda"  # native Western Ghats dwarf breed, ~1-3 L/day
    JERSEY_CROSS = "jersey_cross"  # Jersey x local, ~8-12 L/day, needs more feed/care


class CattleOrigin(enum.StrEnum):
    BORN_ON_ESTATE = "born_on_estate"
    PURCHASED = "purchased"


class AnimalStatus(enum.StrEnum):
    ACTIVE = "active"
    SOLD = "sold"
    DECEASED = "deceased"


class Cattle(Base):
    """One animal. dam/sire point back into this same table: that's the family tree."""

    __tablename__ = "cattle"
    __table_args__ = (
        CheckConstraint("dam_id <> id AND sire_id <> id", name="not_own_parent"),
        CheckConstraint("(status = 'active') = (left_on IS NULL)", name="left_iff_inactive"),
        CheckConstraint("left_on IS NULL OR left_on >= born_on", name="left_after_birth"),
        CheckConstraint(
            "(origin = 'purchased') = (acquired_on IS NOT NULL)"
            " AND (acquired_on IS NULL OR acquired_on >= born_on)",
            name="purchase_dates",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(10), unique=True)  # "C01"
    name: Mapped[str] = mapped_column(String(50))
    sex: Mapped[Sex] = mapped_column(str_enum(Sex, "sex"))
    breed: Mapped[CattleBreed] = mapped_column(str_enum(CattleBreed, "breed"))
    born_on: Mapped[date]
    origin: Mapped[CattleOrigin] = mapped_column(str_enum(CattleOrigin, "origin"))
    acquired_on: Mapped[date | None]
    # NULL for founders whose parents were never recorded on the estate.
    dam_id: Mapped[int | None] = mapped_column(ForeignKey("cattle.id"), index=True)  # mother
    sire_id: Mapped[int | None] = mapped_column(ForeignKey("cattle.id"), index=True)  # father
    group_id: Mapped[int] = mapped_column(ForeignKey("livestock_groups.id"), index=True)
    status: Mapped[AnimalStatus] = mapped_column(
        str_enum(AnimalStatus, "status"), server_default=AnimalStatus.ACTIVE.value
    )
    left_on: Mapped[date | None]  # sold / died
    notes: Mapped[str | None] = mapped_column(Text)

    # Self-referential: two FKs to the same table, so each relationship must say which
    # column it uses (foreign_keys) and which side is the "parent" (remote_side).
    dam: Mapped[Cattle | None] = relationship(
        foreign_keys=[dam_id], remote_side="Cattle.id", back_populates="offspring_as_dam"
    )
    sire: Mapped[Cattle | None] = relationship(
        foreign_keys=[sire_id], remote_side="Cattle.id", back_populates="offspring_as_sire"
    )
    offspring_as_dam: Mapped[list[Cattle]] = relationship(
        foreign_keys=[dam_id], back_populates="dam"
    )
    offspring_as_sire: Mapped[list[Cattle]] = relationship(
        foreign_keys=[sire_id], back_populates="sire"
    )
    group: Mapped[LivestockGroup] = relationship(back_populates="cattle")
    health_events: Mapped[list[CattleHealthEvent]] = relationship(back_populates="animal")
    milkings: Mapped[list[Milking]] = relationship(back_populates="cow")

    def __repr__(self) -> str:
        return f"<Cattle {self.code} {self.name!r} {self.sex} {self.breed}>"


class HealthEventType(enum.StrEnum):
    CHECKUP = "checkup"  # routine weigh + body condition + temperature
    VACCINATION = "vaccination"  # FMD, HS, BQ, brucellosis, lumpy skin...
    DEWORMING = "deworming"
    ILLNESS = "illness"  # diagnosis, e.g. mastitis
    TREATMENT = "treatment"
    INJURY = "injury"


class CattleHealthEvent(Base):
    __tablename__ = "cattle_health_events"
    __table_args__ = (
        CheckConstraint(
            "body_condition_score IS NULL OR body_condition_score BETWEEN 1 AND 5",
            name="bcs_range",
        ),
        CheckConstraint(
            "temperature_c IS NULL OR temperature_c BETWEEN 35 AND 43", name="temperature_range"
        ),
        CheckConstraint("weight_kg IS NULL OR weight_kg > 0", name="weight_positive"),
        CheckConstraint(
            "next_due_on IS NULL OR next_due_on > occurred_on", name="next_due_after_event"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    cattle_id: Mapped[int] = mapped_column(ForeignKey("cattle.id"), index=True)
    occurred_on: Mapped[date]
    event_type: Mapped[HealthEventType] = mapped_column(str_enum(HealthEventType, "event_type"))
    subject: Mapped[str | None] = mapped_column(String(100))  # "FMD", "Mastitis (LH quarter)"
    treatment: Mapped[str | None] = mapped_column(Text)
    performed_by: Mapped[str | None] = mapped_column(String(100))  # vet or keeper
    weight_kg: Mapped[Decimal | None] = mapped_column(Numeric(6, 1))
    body_condition_score: Mapped[Decimal | None] = mapped_column(Numeric(2, 1))  # 1-5 scale
    temperature_c: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    next_due_on: Mapped[date | None]  # booster / follow-up date
    notes: Mapped[str | None] = mapped_column(Text)

    animal: Mapped[Cattle] = relationship(back_populates="health_events")

    def __repr__(self) -> str:
        return f"<CattleHealthEvent {self.event_type} {self.subject!r} on {self.occurred_on}>"


class BreedingEventType(enum.StrEnum):
    HEAT = "heat"  # oestrus observed
    MATING = "mating"  # with the estate bull
    PREGNANCY_CHECK = "pregnancy_check"
    CALVING = "calving"  # calf_id points at the newborn's cattle row
    ABORTION = "abortion"
    DRY_OFF = "dry_off"  # milking stopped ahead of the next calving


class CattleBreedingEvent(Base):
    """A cow's reproductive history. Calving links the calf; mating links the sire."""

    __tablename__ = "cattle_breeding_events"
    __table_args__ = (
        CheckConstraint("(event_type = 'mating') = (sire_id IS NOT NULL)", name="sire_iff_mating"),
        CheckConstraint(
            "(event_type = 'calving') = (calf_id IS NOT NULL)", name="calf_iff_calving"
        ),
        CheckConstraint(
            "(event_type = 'pregnancy_check') = (pregnant IS NOT NULL)",
            name="result_iff_pregnancy_check",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    cow_id: Mapped[int] = mapped_column(ForeignKey("cattle.id"), index=True)
    occurred_on: Mapped[date]
    event_type: Mapped[BreedingEventType] = mapped_column(str_enum(BreedingEventType, "event_type"))
    sire_id: Mapped[int | None] = mapped_column(ForeignKey("cattle.id"))
    calf_id: Mapped[int | None] = mapped_column(ForeignKey("cattle.id"), unique=True)
    pregnant: Mapped[bool | None]
    notes: Mapped[str | None] = mapped_column(Text)

    cow: Mapped[Cattle] = relationship(foreign_keys=[cow_id])
    sire: Mapped[Cattle | None] = relationship(foreign_keys=[sire_id])
    calf: Mapped[Cattle | None] = relationship(foreign_keys=[calf_id])

    def __repr__(self) -> str:
        return f"<CattleBreedingEvent {self.event_type} cow={self.cow_id} on {self.occurred_on}>"


class MilkingSession(enum.StrEnum):
    MORNING = "morning"
    EVENING = "evening"


class Milking(Base):
    """One cow, one milking session. Lactation curves are built from these rows."""

    __tablename__ = "milkings"
    __table_args__ = (
        UniqueConstraint("cattle_id", "milked_on", "session"),
        CheckConstraint("litres > 0", name="litres_positive"),
        CheckConstraint("fat_pct IS NULL OR fat_pct BETWEEN 0 AND 15", name="fat_pct_range"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    cattle_id: Mapped[int] = mapped_column(ForeignKey("cattle.id"), index=True)
    milked_on: Mapped[date]
    session: Mapped[MilkingSession] = mapped_column(str_enum(MilkingSession, "session"))
    litres: Mapped[Decimal] = mapped_column(Numeric(5, 2))
    fat_pct: Mapped[Decimal | None] = mapped_column(Numeric(4, 2))
    milked_by_id: Mapped[int | None] = mapped_column(ForeignKey("workers.id"))

    cow: Mapped[Cattle] = relationship(back_populates="milkings")

    def __repr__(self) -> str:
        return f"<Milking cow={self.cattle_id} {self.milked_on} {self.session} {self.litres} L>"


# --- Bees --------------------------------------------------------------------------


class HiveBoxType(enum.StrEnum):
    NEWTON = "newton"  # Indian standard box for Apis cerana: 8 smaller frames
    LANGSTROTH = "langstroth"  # larger 10-frame box for Apis mellifera (not used yet)


class Hive(Base):
    """The physical box. Colonies come and go; the box stays (until retired)."""

    __tablename__ = "hives"
    __table_args__ = (
        CheckConstraint("brood_frames BETWEEN 1 AND 10", name="brood_frames_range"),
        CheckConstraint("super_count BETWEEN 0 AND 3", name="super_count_range"),
        CheckConstraint("retired_on IS NULL OR retired_on >= installed_on", name="retired_after"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(10), unique=True)  # "HV-01"
    group_id: Mapped[int] = mapped_column(ForeignKey("livestock_groups.id"), index=True)
    fence_position_m: Mapped[int]  # distance along the corridor boundary, for the map
    box_type: Mapped[HiveBoxType] = mapped_column(str_enum(HiveBoxType, "box_type"))
    brood_frames: Mapped[int]  # frames in the brood chamber
    super_count: Mapped[int]  # honey chambers stacked on top
    installed_on: Mapped[date]
    retired_on: Mapped[date | None]  # NULL = box still in service
    notes: Mapped[str | None] = mapped_column(Text)

    group: Mapped[LivestockGroup] = relationship(back_populates="hives")
    colonies: Mapped[list[BeeColony]] = relationship(back_populates="hive")
    harvests: Mapped[list[HoneyHarvest]] = relationship(back_populates="hive")

    def __repr__(self) -> str:
        return f"<Hive {self.code} {self.box_type}>"


class ColonyOrigin(enum.StrEnum):
    SWARM_CAPTURE = "swarm_capture"
    SPLIT = "split"  # divided from another estate colony
    PURCHASED = "purchased"


class ColonyEndReason(enum.StrEnum):
    ABSCONDED = "absconded"  # whole colony leaves -- common in Apis cerana
    COLLAPSED = "collapsed"  # died out, e.g. Thai sacbrood virus
    MERGED = "merged"  # combined into another colony


class BeeColony(Base):
    """A colony's occupancy of one hive box, from establishment to its end (if any)."""

    __tablename__ = "bee_colonies"
    __table_args__ = (
        CheckConstraint("(ended_on IS NULL) = (end_reason IS NULL)", name="end_reason_iff_ended"),
        CheckConstraint("ended_on IS NULL OR ended_on >= established_on", name="ended_after"),
        # At most one *living* colony per box: a partial unique index (WHERE ended_on IS
        # NULL) -- ended colonies don't count, so a box can have any number of those.
        Index(
            "uq_bee_colonies_one_active_per_hive",
            "hive_id",
            unique=True,
            postgresql_where=text("ended_on IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    hive_id: Mapped[int] = mapped_column(ForeignKey("hives.id"), index=True)
    species_name: Mapped[str] = mapped_column(String(50), server_default="Apis cerana indica")
    origin: Mapped[ColonyOrigin] = mapped_column(str_enum(ColonyOrigin, "origin"))
    established_on: Mapped[date]
    ended_on: Mapped[date | None]
    end_reason: Mapped[ColonyEndReason | None] = mapped_column(
        str_enum(ColonyEndReason, "end_reason")
    )

    hive: Mapped[Hive] = relationship(back_populates="colonies")
    queens: Mapped[list[Queen]] = relationship(back_populates="colony")

    def __repr__(self) -> str:
        return f"<BeeColony hive={self.hive_id} since {self.established_on}>"


class QueenOrigin(enum.StrEnum):
    ORIGINAL = "original"  # came with the colony
    SUPERSEDURE = "supersedure"  # colony raised its own replacement
    REQUEENED = "requeened"  # beekeeper introduced a new queen


class Queen(Base):
    __tablename__ = "queens"
    __table_args__ = (
        CheckConstraint(
            "replaced_on IS NULL OR replaced_on >= introduced_on", name="replaced_after"
        ),
        Index(
            "uq_queens_one_reigning_per_colony",
            "colony_id",
            unique=True,
            postgresql_where=text("replaced_on IS NULL"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    colony_id: Mapped[int] = mapped_column(ForeignKey("bee_colonies.id"), index=True)
    origin: Mapped[QueenOrigin] = mapped_column(str_enum(QueenOrigin, "origin"))
    introduced_on: Mapped[date]
    replaced_on: Mapped[date | None]  # NULL = still reigning (or colony ended with her)

    colony: Mapped[BeeColony] = relationship(back_populates="queens")

    def __repr__(self) -> str:
        return f"<Queen colony={self.colony_id} since {self.introduced_on}>"


class NectarFlow(Base):
    """A flowering season that bees forage on, e.g. the coffee-blossom flow."""

    __tablename__ = "nectar_flows"
    __table_args__ = (CheckConstraint("ends_on > starts_on", name="ends_after_starts"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(20), unique=True)  # "2026-COFFEE"
    name: Mapped[str] = mapped_column(String(100))
    flora: Mapped[str | None] = mapped_column(Text)
    starts_on: Mapped[date]
    ends_on: Mapped[date]

    def __repr__(self) -> str:
        return f"<NectarFlow {self.code} {self.starts_on}..{self.ends_on}>"


class HoneyHarvest(Base):
    __tablename__ = "honey_harvests"
    __table_args__ = (
        UniqueConstraint("hive_id", "harvested_on"),
        CheckConstraint("honey_kg > 0", name="honey_kg_positive"),
        CheckConstraint("frames_extracted > 0", name="frames_positive"),
        CheckConstraint(
            "moisture_pct IS NULL OR moisture_pct BETWEEN 10 AND 30", name="moisture_range"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    hive_id: Mapped[int] = mapped_column(ForeignKey("hives.id"), index=True)
    flow_id: Mapped[int | None] = mapped_column(ForeignKey("nectar_flows.id"), index=True)
    harvested_on: Mapped[date]
    frames_extracted: Mapped[int]
    honey_kg: Mapped[Decimal] = mapped_column(Numeric(5, 2))
    # Apis cerana honey runs wetter than mellifera; >~22% risks fermentation.
    moisture_pct: Mapped[Decimal | None] = mapped_column(Numeric(3, 1))
    harvested_by_id: Mapped[int | None] = mapped_column(ForeignKey("workers.id"))
    notes: Mapped[str | None] = mapped_column(Text)

    hive: Mapped[Hive] = relationship(back_populates="harvests")
    flow: Mapped[NectarFlow | None] = relationship()

    def __repr__(self) -> str:
        return f"<HoneyHarvest hive={self.hive_id} {self.harvested_on} {self.honey_kg} kg>"


class EstateClock(Base):
    """The estate's "now", mirrored from the MQTT clock (exactly one row, id = 1).

    SQL reads it through estate_now() / estate_today(), so views and queries answer
    "as of the estate's current moment" -- not the real wall-clock date.
    """

    __tablename__ = "estate_clock"
    __table_args__ = (CheckConstraint("id = 1", name="single_row"),)

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    sim_time: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # sim time at wall_at
    wall_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # real time anchor
    speed: Mapped[float]
    running: Mapped[bool]


# --- Digital twin (Phase 4) --------------------------------------------------------


class TwinRun(Base):
    """One start of the twin service. model_fingerprint hashes the simulator's physics
    code the twin uses; if it changes, the twin re-syncs from scratch."""

    __tablename__ = "twin_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # wall clock
    model_fingerprint: Mapped[str] = mapped_column(String(64))
    resynced: Mapped[bool] = mapped_column(server_default="false")
    notes: Mapped[str | None] = mapped_column(Text)
    # Its progress, for the stepped clock (P5): the first hour not yet processed, the estate
    # time it last looked at, whether it is waiting for readings the clock must bring, and the
    # last day its daily estimators ran.
    next_hour: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    seen: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    blocked: Mapped[bool | None] = mapped_column()
    daily_done: Mapped[date | None] = mapped_column(Date)


class TwinState(Base):
    """The twin's belief about one attribute of one entity at one sim time.

    A TimescaleDB hypertable. `sd` is the twin's uncertainty (NULL = not estimated);
    `source` says how the belief was formed: 'observed' (last reading), 'estimated'
    (physics-informed filter), 'forecast', 'model' ...
    """

    __tablename__ = "twin_state"

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    entity: Mapped[str] = mapped_column(String(40), primary_key=True)  # "block:B3", "sensor:..."
    attribute: Mapped[str] = mapped_column(String(40), primary_key=True)  # "soil_moisture"
    value: Mapped[float | None]
    sd: Mapped[float | None]
    # (part of the key: the observed twin and the estimators both write e.g.
    # block:B3 / soil_moisture for the same hour -- one row each)
    source: Mapped[str] = mapped_column(String(20), primary_key=True)
    age_minutes: Mapped[float | None]  # how old the underlying observation was


class WorldEntity(Base):
    """Where an entity stands in the virtual estate (local metres; z = m a.s.l.).

    `key` is "<kind>:<code>" (e.g. "plant:B3-RB-00147", "animal:C04"); `group_label`
    is the entity's place in the navigator (e.g. "Coffee row 012"). Rebuilt from code
    by `python -m coffwe.twin build-world`; `layout_version` says which layout.
    """

    __tablename__ = "world_entities"

    key: Mapped[str] = mapped_column(String(48), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), index=True)
    code: Mapped[str] = mapped_column(String(32))
    name: Mapped[str] = mapped_column(String(80))
    area: Mapped[str] = mapped_column(String(12), index=True)
    group_label: Mapped[str] = mapped_column(String(60))
    x: Mapped[float]
    y: Mapped[float]
    z: Mapped[float]
    attrs: Mapped[dict] = mapped_column(JSONB, server_default="{}")
    layout_version: Mapped[str] = mapped_column(String(16))


class PlantState(Base):
    """Weekly snapshot of every plant's true state (the simulator's view).

    A TimescaleDB hypertable: ~45k rows a week. `health` 0-1; `rust` and `defoliation`
    are shares of the bush's leaf area; `borer` the share of its berries bored.
    """

    __tablename__ = "plant_state"
    __table_args__ = (Index("ix_plant_state_tag_time", "tag", "time"),)  # one plant's history

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    tag: Mapped[str] = mapped_column(String(16), primary_key=True)
    status: Mapped[str] = mapped_column(String(16))
    health: Mapped[float] = mapped_column(REAL)
    rust: Mapped[float] = mapped_column(REAL)
    defoliation: Mapped[float] = mapped_column(REAL)
    borer: Mapped[float] = mapped_column(REAL)
    cherry_kg: Mapped[float] = mapped_column(REAL)
    age_years: Mapped[float] = mapped_column(REAL)


class PlantEvent(Base):
    """A plant died (and why) or was replanted."""

    __tablename__ = "plant_events"

    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[date] = mapped_column(index=True)
    tag: Mapped[str] = mapped_column(String(16), index=True)
    event: Mapped[str] = mapped_column(String(16))
    # (80: a replanting's cause carries its planting number -- "gap filling, with the rains
    # (planting no. 2)" is 44 characters; Phase 6 M1 found 40 stopping the books in the rains)
    cause: Mapped[str | None] = mapped_column(String(80))


class PlantObservation(Base):
    """What a scout (or the pickers) recorded about one plant -- the estate's knowledge.

    rust_class 0-3 (none seen / light / moderate / severe); bored_of_30: bored berries in
    a 30-berry sample; seen: alive / dead / quick wilt / fruit rot.
    """

    __tablename__ = "plant_observations"

    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[date] = mapped_column(index=True)
    tag: Mapped[str] = mapped_column(String(16), index=True)
    observer: Mapped[str] = mapped_column(String(16))
    seen: Mapped[str] = mapped_column(String(16))
    rust_class: Mapped[int | None] = mapped_column(SmallInteger)
    bored_of_30: Mapped[int | None] = mapped_column(SmallInteger)
    # M8: machine scouting -- who (person / drone / rover) and how sure; what else they saw
    source: Mapped[str] = mapped_column(String(8), server_default="person")
    confidence: Mapped[float | None]
    ripe_of_50: Mapped[int | None] = mapped_column(SmallInteger)
    defoliation: Mapped[float | None]
    stress: Mapped[float | None]


class EntityState(Base):
    """Daily status and health (0-1) of each animal, hive, machine and worker.

    A TimescaleDB hypertable; `detail` holds the entity-specific numbers (a cow's days in
    milk, a hive's frames of bees, a machine's wear, a worker's activity and location).
    """

    __tablename__ = "entity_state"
    __table_args__ = (Index("ix_entity_state_entity_time", "entity", "time"),)

    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    entity: Mapped[str] = mapped_column(String(48), primary_key=True)
    status: Mapped[str] = mapped_column(String(24))
    health: Mapped[float] = mapped_column(REAL)
    detail: Mapped[dict] = mapped_column(JSONB, server_default="{}")


class ControlLog(Base):
    """The audit trail of the living estate: every control you (or the manager) made.

    side: 'nature' (weather, introduced pests -- the simulator) or 'manage' (policies,
    orders, the fertilizer plan -- what a real manager can do). Times are estate time.
    """

    __tablename__ = "control_log"

    control_id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    side: Mapped[str] = mapped_column(String(8))
    kind: Mapped[str] = mapped_column(String(24))
    params: Mapped[dict] = mapped_column(JSONB, server_default="{}")
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    note: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(12))
    result: Mapped[dict] = mapped_column(JSONB, server_default="{}")


class SoilTest(Base):
    """A lab soil test of one block: plant-available N, P, K (kg/ha) and pH.

    Measured with the lab's error -- what the estate *knows* about its soil fertility.
    """

    __tablename__ = "soil_tests"

    id: Mapped[int] = mapped_column(primary_key=True)
    tested_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    n_kg_ha: Mapped[float]
    p_kg_ha: Mapped[float]
    k_kg_ha: Mapped[float]
    ph: Mapped[float]
    reason: Mapped[str | None] = mapped_column(String(40))


class TrackerPing(Base):
    """A position report from a tracker: a worker badge heard by a zone gateway (zone),
    or a GPS fix from a vehicle or a cow collar (x, y in estate metres). A hypertable."""

    __tablename__ = "tracker_pings"
    __table_args__ = (Index("ix_tracker_pings_entity_time", "entity", "measured_at"),)

    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    device: Mapped[str] = mapped_column(String(24), primary_key=True)
    entity: Mapped[str] = mapped_column(String(48))
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    zone: Mapped[str | None] = mapped_column(String(16))
    x: Mapped[float | None]
    y: Mapped[float | None]
    battery_v: Mapped[float | None]


class TwinEvent(Base):
    """Something the twin inferred happened (or noticed was missing): a water gain in a
    block the weather can't explain, a harvest, a spray... and, after reconciliation,
    whether it matched your orders and the estate's records ('matched', 'unrecorded',
    'not done', 'open')."""

    __tablename__ = "twin_events"
    __table_args__ = (Index("ix_twin_events_time", "time"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    time: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # estate time it happened
    entity: Mapped[str] = mapped_column(String(48))  # "block:B5"
    kind: Mapped[str] = mapped_column(String(32))  # "water gain"
    amount: Mapped[float | None]  # mm, kg, ... (see unit)
    unit: Mapped[str | None] = mapped_column(String(12))
    status: Mapped[str] = mapped_column(String(16), server_default="open")
    detail: Mapped[dict] = mapped_column(JSONB, server_default="{}")


class BlossomRecord(Base):
    """Blossom diary: the day flowers opened in a block, and the manager's eyeball
    estimate of the share of the year's buds that opened."""

    __tablename__ = "blossom_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    opened_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    variety: Mapped[str] = mapped_column(String(2))
    shower_mm: Mapped[float]
    opened_pct: Mapped[int]


class CropCount(Base):
    """Pre-harvest crop count: berries on sample bushes, and the kg per bush they imply."""

    __tablename__ = "crop_counts"

    id: Mapped[int] = mapped_column(primary_key=True)
    counted_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    variety: Mapped[str] = mapped_column(String(2))
    bushes: Mapped[int]
    berries_per_bush: Mapped[float]
    est_kg_per_bush: Mapped[float]


class RipenessCount(Base):
    """Weekly ripeness scouting: berries sorted green / ripe / over-ripe."""

    __tablename__ = "ripeness_counts"

    id: Mapped[int] = mapped_column(primary_key=True)
    scouted_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    variety: Mapped[str] = mapped_column(String(2))
    green: Mapped[int]
    ripe: Mapped[int]
    overripe: Mapped[int]


class PickingRegister(Base):
    """The supervisor's picking register: bushes covered and kg weighed, per block a day."""

    __tablename__ = "picking_register"

    id: Mapped[int] = mapped_column(primary_key=True)
    picked_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    variety: Mapped[str] = mapped_column(String(2))
    bushes_covered: Mapped[int]
    picked_kg: Mapped[float]


class HiveInspection(Base):
    """The beekeeper's inspection: frames of bees counted, stores judged by hefting."""

    __tablename__ = "hive_inspections"

    id: Mapped[int] = mapped_column(primary_key=True)
    inspected_on: Mapped[date] = mapped_column(index=True)
    hive_id: Mapped[int] = mapped_column(ForeignKey("hives.id"), index=True)
    frames: Mapped[float]
    stores_kg: Mapped[float]


class WeatherRegister(Base):
    """The estate's daily weather register: rain and min/max temperature at the mast."""

    __tablename__ = "weather_register"

    day: Mapped[date] = mapped_column(primary_key=True)
    rain_mm: Mapped[float]
    tmin_c: Mapped[float]
    tmax_c: Mapped[float]
    tmean_c: Mapped[float]


class SensorServiceLog(Base):
    """The technician's log: a sensor or station cleaned, recalibrated, replaced, given a new
    battery, or its radio fixed -- what the twin knows about repairs (M5)."""

    __tablename__ = "sensor_service_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    serviced_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    station_id: Mapped[int] = mapped_column(ForeignKey("sensor_stations.id"), index=True)
    sensor_id: Mapped[int | None] = mapped_column(ForeignKey("sensors.id"))
    job: Mapped[str] = mapped_column(String(16))
    notes: Mapped[str | None] = mapped_column(Text)


class TwinAlert(Base):
    """Something the twin thinks needs attention (M5): a faulty sensor or station, an entity
    at risk, stock running low. Raised, updated while it lasts, resolved when it's over.
    `detail` holds the evidence numbers and any suggested order."""

    __tablename__ = "twin_alerts"
    __table_args__ = (Index("ix_twin_alerts_raised", "raised_at"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    raised_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # estate time
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    entity: Mapped[str] = mapped_column(String(48))  # "sensor:FS-B4-soil_moisture", "block:B5"
    kind: Mapped[str] = mapped_column(String(32))  # "stuck", "battery failing", "low stock"
    category: Mapped[str] = mapped_column(String(16))  # sensor / station / block / cow / ...
    severity: Mapped[str] = mapped_column(String(8))  # urgent / act / watch / info
    title: Mapped[str] = mapped_column(String(160))
    evidence: Mapped[str] = mapped_column(Text)
    quarantine: Mapped[bool] = mapped_column(server_default="false")
    detail: Mapped[dict] = mapped_column(JSONB, server_default="{}")


class ProduceLot(Base):
    """A lot of pepper, areca or honey from harvest to dispatch (M5c). Coffee has its own
    batches (harvest_batches) with the same stages."""

    __tablename__ = "produce_lots"

    id: Mapped[int] = mapped_column(primary_key=True)
    code: Mapped[str] = mapped_column(String(24), unique=True)  # "PP-261220-B3"
    product: Mapped[str] = mapped_column(String(12), index=True)  # pepper / areca / honey
    source: Mapped[str] = mapped_column(String(12))  # block or hive code
    harvested_on: Mapped[date] = mapped_column(index=True)
    fresh_kg: Mapped[float]
    dry_kg: Mapped[float | None]
    stage: Mapped[str] = mapped_column(String(12))  # harvested / drying / stored / dispatched
    stage_since: Mapped[date | None]
    site: Mapped[str | None] = mapped_column(String(12))  # DRY (yard) / STORE
    dispatched_on: Mapped[date | None]


class HiveFeeding(Base):
    """The beekeeper's feeding log: sugar syrup given to a colony, and why (your order, or
    the sugar-feeding policy). The twin adds it to the hive's stores."""

    __tablename__ = "hive_feedings"

    id: Mapped[int] = mapped_column(primary_key=True)
    fed_on: Mapped[date] = mapped_column(index=True)
    hive_id: Mapped[int] = mapped_column(ForeignKey("hives.id"), index=True)
    sugar_kg: Mapped[float]
    reason: Mapped[str | None] = mapped_column(String(32))


class RegionalForecastRecord(Base):
    """The district weather forecast the estate receives each evening, for 1-7 days ahead
    (IMD-style: issued for lower, warmer ground than the estate). The twin's weather
    models correct it with the estate's own mast."""

    __tablename__ = "regional_forecasts"

    id: Mapped[int] = mapped_column(primary_key=True)
    issued_on: Mapped[date] = mapped_column(index=True)
    target_day: Mapped[date] = mapped_column(index=True)
    lead_days: Mapped[int] = mapped_column(SmallInteger)
    rain_mm: Mapped[float]
    rain_chance: Mapped[float]
    tmax_c: Mapped[float]
    tmin_c: Mapped[float]
    rh_pct: Mapped[float]
    wind_ms: Mapped[float]


class TrapCount(Base):
    """The weekly berry-borer pheromone trap round: beetles caught per block."""

    __tablename__ = "trap_counts"

    id: Mapped[int] = mapped_column(primary_key=True)
    counted_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    traps: Mapped[int]
    catch: Mapped[int]


class SprayRecord(Base):
    """The IPM log: each spray or field action against pests (Bordeaux mixture, Beauveria,
    gleaning...), per block, with the scouted level that triggered it."""

    __tablename__ = "ipm_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    done_on: Mapped[date] = mapped_column(index=True)
    block_id: Mapped[int] = mapped_column(ForeignKey("blocks.id"), index=True)
    action: Mapped[str] = mapped_column(String(32))
    scouted: Mapped[float | None]


class AnswerKey(Base):
    """The simulator's truth, day by day, for grading the twin's forecasts (M6). Only the
    scoreboard reads it -- never the twin, which must forecast from what the estate knows."""

    __tablename__ = "answer_key_daily"

    day: Mapped[date] = mapped_column(primary_key=True)
    entity: Mapped[str] = mapped_column(String(48), primary_key=True)
    attr: Mapped[str] = mapped_column(String(32), primary_key=True)
    value: Mapped[float]


class TwinForecast(Base):
    """What the twin's models forecast each night (M6): a value (or a probability) for an
    entity on a target day, with its range."""

    __tablename__ = "twin_forecasts"

    id: Mapped[int] = mapped_column(primary_key=True)
    made_on: Mapped[date] = mapped_column(index=True)
    model: Mapped[str] = mapped_column(String(32), index=True)
    entity: Mapped[str] = mapped_column(String(48), index=True)
    target_day: Mapped[date] = mapped_column(index=True)
    value: Mapped[float]
    lo: Mapped[float | None]
    hi: Mapped[float | None]
    detail: Mapped[dict | None] = mapped_column(JSONB)


class WhatIfRun(Base):
    """A what-if (M7): plans tried on copies of the estate across plausible weathers."""

    __tablename__ = "whatif_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # estate time
    spec: Mapped[dict] = mapped_column(JSONB)  # plans, horizon, weathers, starts
    status: Mapped[str] = mapped_column(String(12))  # running / done / failed
    progress: Mapped[float] = mapped_column(default=0.0)
    result: Mapped[dict | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)


class PriceEntry(Base):
    """The price list the what-if's money view uses (rupees; editable)."""

    __tablename__ = "price_list"

    code: Mapped[str] = mapped_column(String(32), primary_key=True)
    rupees: Mapped[float]


class PlantDetection(Base):
    """A scouting machine's raw detection at a bush, as it arrived over MQTT (M8): before the
    twin's processing matched it to a plant, de-duplicated and calibrated it."""

    __tablename__ = "plant_detections"

    device: Mapped[str] = mapped_column(String(16), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    kind: Mapped[str] = mapped_column(String(8))
    measured_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    tag: Mapped[str | None] = mapped_column(String(16))
    x: Mapped[float]
    y: Mapped[float]
    dead: Mapped[bool]
    rust_class: Mapped[int | None] = mapped_column(SmallInteger)
    defoliation: Mapped[float | None]
    stress: Mapped[float | None]
    ripe_share: Mapped[float | None]
    bored_of_30: Mapped[int | None] = mapped_column(SmallInteger)
    ripe_of_50: Mapped[int | None] = mapped_column(SmallInteger)
    confidence: Mapped[float]
    # what the twin's processing made of it
    status: Mapped[str | None] = mapped_column(String(12))  # used / duplicate / unmatched / low
    matched_tag: Mapped[str | None] = mapped_column(String(16))


class ScoutLabel(Base):
    """The truth behind each machine detection (M8): the answer key for grading the machines
    and the processing. Written by the simulator; the twin never reads it."""

    __tablename__ = "scout_labels"

    device: Mapped[str] = mapped_column(String(16), primary_key=True)
    seq: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    tag: Mapped[str] = mapped_column(String(16))
    alive: Mapped[bool]
    rust: Mapped[float]
    defoliation: Mapped[float]
    borer: Mapped[float]
    ripe_share: Mapped[float]


class TwinPlant(Base):
    """The twin's belief about each coffee bush (M8c): rust grade probabilities and borer,
    from every observation (people, drone, rover) and the bush's neighbours. Latest only."""

    __tablename__ = "twin_plants"

    tag: Mapped[str] = mapped_column(String(16), primary_key=True)
    updated_on: Mapped[date]
    rust_class: Mapped[float]  # expected grade 0-3
    p_rust2: Mapped[float]  # chance it's grade 2 or worse
    rust_sure: Mapped[float]  # how sure (the largest grade probability)
    borer: Mapped[float]  # expected share of berries bored
    borer_sd: Mapped[float]
    last_seen: Mapped[date | None]
    seen_by: Mapped[str | None] = mapped_column(String(32))


class BrainProposal(Base):
    """Phase 5: an action an AI brain proposed -- and what became of it. Routed to the Inbox
    (a person approves, edits or rejects it) or, when the brain may act and it is within its
    limits, sent as an order straight away. Every decision stays here, with its evidence."""

    __tablename__ = "brain_proposals"
    __table_args__ = (
        Index("ix_brain_proposals_status", "status"),
        Index("ix_brain_proposals_made", "made_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    made_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # estate time
    brain: Mapped[str] = mapped_column(String(16))  # water / harvest / pest / herd
    rule: Mapped[str] = mapped_column(String(48))
    key: Mapped[str] = mapped_column(String(96))  # what it is about, to dedupe: "irrigate:B7"
    title: Mapped[str] = mapped_column(String(160))
    evidence: Mapped[str] = mapped_column(Text)
    urgency: Mapped[str] = mapped_column(String(8))  # urgent / act / watch
    params: Mapped[dict] = mapped_column(JSONB)  # the order: {"action": "irrigate", ...}
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # when the job is for
    route: Mapped[str] = mapped_column(String(8))  # inbox / auto
    why_inbox: Mapped[str | None] = mapped_column(String(160))  # e.g. "outside the limits: ..."
    status: Mapped[str] = mapped_column(String(12))  # pending/approved/rejected/sent/expired/failed
    decided_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    decided_by: Mapped[str | None] = mapped_column(String(32))  # "you" / "brain (within limits)"
    control_id: Mapped[int | None]  # the order it became
    detail: Mapped[dict] = mapped_column(JSONB, server_default="{}")  # numbers behind it, notes


class BrainRun(Base):
    """Each time the orchestrator ran: when, which brains at which level, what came of it."""

    __tablename__ = "brain_runs"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime(timezone=True))  # estate time
    kind: Mapped[str] = mapped_column(String(12))  # nightly / hourly
    levels: Mapped[dict] = mapped_column(JSONB)  # {"water": "act", ...}
    summary: Mapped[dict] = mapped_column(JSONB, server_default="{}")  # counts, conflicts, errors
