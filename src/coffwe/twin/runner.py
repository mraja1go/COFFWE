"""The twin as its own service: `python -m coffwe.twin run`.

It is a separate process that can only read Postgres (what ingestion stored from the
sensors, the estate's records, your orders) -- it never sees the simulator. Each estate
hour, once that hour's readings have had time to arrive, it:

  1. reads the hour's weather (the estate mast) and soil-moisture probe readings --
     only those that have *arrived* (received_at) by the time it processes the hour, as a
     real twin would. An hour is processed once the clock is ARRIVAL_LAG past it *and* the
     feed has delivered mast readings that far past it too (the data watermark), or the mast has
     been silent for MAX_WAIT; catching up, it's everything delivered so far. Readings that
     arrive after their hour was processed are lost to it.
  2. steps its filters (soil water: twin/soilwater.py; more in M4b, M4c)
  3. writes its beliefs to twin_state (value +- sd, source 'estimated') and anything it
     inferred happened to twin_events

It checkpoints itself (data/twin/twin.pkl) and resumes; if the estate was started over
(its run table emptied, or its clock went back), the twin starts over too.
"""

import hashlib
import pickle
import time
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import psycopg

from coffwe.estate_data import BLOCKS
from coffwe.twin.alerts import EntityAlerts
from coffwe.twin.crop import CropFilter, block_from_mast
from coffwe.twin.diagnosis import Diagnoser, Reading
from coffwe.twin.forecasts import Forecaster
from coffwe.twin.inventory import InventoryAlerts
from coffwe.twin.livestock import LivestockFilter
from coffwe.twin.plantwin import PlantTwin
from coffwe.twin.reconcile import reconcile_day
from coffwe.twin.scoutproc import ScoutProcessor
from coffwe.twin.service import model_fingerprint
from coffwe.twin.soilwater import SoilWaterFilter

IST = ZoneInfo("Asia/Kolkata")
ESTIMATORS = (
    "soilwater.py",
    "crop.py",
    "livestock.py",
    "reconcile.py",
    "diagnosis.py",
    "alerts.py",
    "inventory.py",
    "forecasts.py",
    "scoutproc.py",
    "plantwin.py",
    "runner.py",
)
BLOOM_DAYS = 4  # coffee flowers stay open (and full of nectar) ~3-4 days
SPINUP_DAYS = 450  # on a fresh start, replay the crop records back to last year's blossom
REPLAY_DAYS = 21  # ...and the herd and hive records over the last three weeks
DATA_WAIT_S = 120  # a fresh estate delivers its sensors' backfill in the first seconds

CHECKPOINT = Path(__file__).resolve().parents[3] / "data" / "twin" / "twin.pkl"
ARRIVAL_LAG = timedelta(minutes=20)  # wait this long after an hour ends for its readings
# ...and for the feed itself to be that far past the hour (the data watermark: the newest mast
# reading delivered), however far the clock has run ahead -- unless the mast is silent this long:
MAX_WAIT = timedelta(hours=6)
WEATHER = (
    "rainfall",
    "air_temperature",
    "relative_humidity",
    "solar_radiation",
    "barometric_pressure",
)
FALLBACK = {  # if the mast is silent and there's nothing before: a mild dry hour
    "rainfall": 0.0,
    "air_temperature": 20.0,
    "relative_humidity": 80.0,
    "solar_radiation": 0.0,
    "barometric_pressure": 875.0,
}
MAX_HOURS_PER_TICK = 48
CHECKPOINT_EVERY_H = 24

# The newest mast reading delivered so far: how far the feed has really got. (M9: deciding an
# hour by the clock alone closed hours before their data arrived -- at high speed, and after
# the estate's clock raced ahead -- and the soil-water twin drifted, confident and wrong.)
WATERMARK = """
SELECT max(m) FROM (SELECT (SELECT r.measured_at FROM sensor_readings r WHERE r.sensor_id = s.id
  AND r.received_at <= %(now)s ORDER BY r.measured_at DESC LIMIT 1) m
  FROM sensors s WHERE s.code LIKE 'WX-CORE-%%') x
"""

READINGS = """
SELECT s.code, r.measured_at, r.value FROM sensor_readings r JOIN sensors s ON s.id = r.sensor_id
WHERE r.measured_at >= %(t0)s AND r.measured_at < %(t1)s AND r.received_at <= %(seen)s
  AND r.quality = 'ok'
  AND (s.code LIKE 'WX-CORE-%%' OR s.code LIKE 'FS-%%-soil_moisture')
"""


@dataclass
class TwinState:
    run_id: int
    fingerprint: str
    next_hour: datetime  # the first estate hour not yet processed
    soil: SoilWaterFilter
    crop: CropFilter = field(default_factory=CropFilter)
    livestock: LivestockFilter | None = None  # set up on the first day it runs
    daily_done: date | None = None  # the last estate day the daily estimators have run
    last_wx: dict = field(default_factory=lambda: dict(FALLBACK))
    diag: Diagnoser = field(default_factory=Diagnoser)
    entity_alerts: EntityAlerts = field(default_factory=EntityAlerts)
    inventory_alerts: InventoryAlerts = field(default_factory=InventoryAlerts)
    forecaster: Forecaster = field(default_factory=Forecaster)  # M6: the models, nightly
    scouts: ScoutProcessor = field(default_factory=ScoutProcessor)  # M8: machine detections
    plants: PlantTwin = field(default_factory=PlantTwin)  # M8c: every coffee bush
    diag_seen: datetime | None = None  # readings that arrived up to here have been looked at
    stats: dict = field(default_factory=lambda: {"hours": 0, "rows": 0, "events": 0})


def fingerprint() -> str:
    """The simulator's physics the twin borrows, plus the twin's own estimator code."""
    h = hashlib.sha256(model_fingerprint().encode())
    for name in ESTIMATORS:
        h.update((Path(__file__).parent / name).read_bytes())
    return h.hexdigest()


def _jsonable(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, datetime | date) else v) for k, v in d.items()}


def hour_floor(t: datetime) -> datetime:
    """The start of the estate hour (IST) t falls in. (Flooring in whatever timezone the
    database hands back -- +08:00 on this machine -- put the twin's hours 30 min off.)"""
    return t.astimezone(IST).replace(minute=0, second=0, microsecond=0)


class TwinRunner:
    def __init__(self, db_url: str, checkpoint: Path = CHECKPOINT) -> None:
        self.db_url = db_url
        self.checkpoint = checkpoint
        self.s: TwinState | None = None

    # --- lifecycle -------------------------------------------------------------------

    def start(self, wait_s: float = 0.0) -> dict:
        fp = fingerprint()
        first = self._first_reading(wait_s)
        with psycopg.connect(self.db_url) as c:
            runs = {r[0] for r in c.execute("SELECT id FROM twin_runs")}
            now = c.execute("SELECT estate_now()").fetchone()[0]
        s = self._load()
        if s is not None and (s.run_id not in runs or s.fingerprint != fp or s.next_hour > now):
            s = None  # the estate started over (or the physics changed): so do we
        if s is None:
            with psycopg.connect(self.db_url) as c:
                c.execute("DELETE FROM twin_state WHERE source = 'estimated'")
                c.execute("DELETE FROM twin_events")
                c.execute("DELETE FROM twin_alerts")
                run_id = c.execute(
                    "INSERT INTO twin_runs (started_at, model_fingerprint, resynced, notes)"
                    " VALUES (%s, %s, true, 'twin estimators started') RETURNING id",
                    (datetime.now(UTC), fp),
                ).fetchone()[0]
            start = hour_floor(first) if first else hour_floor(now)
            s = TwinState(run_id, fp, start, SoilWaterFilter())
            fresh = True
        else:
            fresh = False
        self.s = s
        if fresh:
            self._replay_days(now)
        return {"run_id": s.run_id, "fresh": fresh, "from": s.next_hour.isoformat()}

    def _first_reading(self, wait_s: float) -> datetime | None:
        """The first soil-probe reading -- waiting (up to wait_s) for the estate's sensor
        backfill to be ingested, then a little longer for the burst to finish."""
        deadline = time.monotonic() + wait_s
        while True:
            with psycopg.connect(self.db_url) as c:
                first = c.execute(
                    "SELECT min(measured_at) FROM sensor_readings r JOIN sensors s"
                    " ON s.id = r.sensor_id WHERE s.code LIKE 'FS-%%-soil_moisture'"
                ).fetchone()[0]
            if first is not None or time.monotonic() >= deadline:
                if first is not None and wait_s:
                    time.sleep(5)
                return first
            time.sleep(2)

    def _load(self) -> TwinState | None:
        if not self.checkpoint.exists():
            return None
        try:
            return pickle.loads(self.checkpoint.read_bytes())
        except Exception:  # an old or broken checkpoint: start over
            return None

    def save(self) -> None:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.checkpoint.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps(self.s))
        tmp.replace(self.checkpoint)

    # --- running ---------------------------------------------------------------------

    def tick(self) -> int:
        """Process every estate hour whose readings have had time to arrive."""
        s = self.s
        with psycopg.connect(self.db_url) as c:
            now = c.execute("SELECT estate_now()").fetchone()[0]
            fed = c.execute(WATERMARK, {"now": now}).fetchone()[0]
            done = 0
            while done < MAX_HOURS_PER_TICK:
                due = s.next_hour + timedelta(hours=1) + ARRIVAL_LAG
                if due > now:
                    break
                if (fed is None or fed < due) and now < due - ARRIVAL_LAG + MAX_WAIT:
                    break  # the feed hasn't got ARRIVAL_LAG past the hour yet: wait for it
                self._hour(c, s.next_hour, now)  # whatever has arrived by now
                s.next_hour += timedelta(hours=1)
                done += 1
                if s.stats["hours"] % CHECKPOINT_EVERY_H == 0:
                    self.save()
            if s.daily_done is not None:  # days whose books arrived after their hour 23
                last = (hour_floor(s.next_hour) - timedelta(hours=1)).astimezone(IST)
                finished = last.date() if last.hour == 23 else last.date() - timedelta(days=1)
                self._daily_catch_up(c, finished)
                c.commit()
        return done

    def _hour(self, c: psycopg.Connection, t0: datetime, seen: datetime) -> None:
        s = self.s
        t1 = t0 + timedelta(hours=1)
        rows = c.execute(READINGS, {"t0": t0, "t1": t1, "seen": seen}).fetchall()
        wx_vals: dict[str, list[float]] = {m: [] for m in WEATHER}
        probes: dict[str, list[float]] = {}
        for code, _at, value in rows:
            if code.startswith("WX-CORE-"):
                m = code[len("WX-CORE-") :]
                if m in wx_vals:
                    wx_vals[m].append(value)
            else:
                probes.setdefault(code.split("-")[1], []).append(value)
        wx = {}
        for m, vals in wx_vals.items():
            if not vals:
                wx[m] = 0.0 if m == "rainfall" else s.last_wx[m]  # silent mast: carry on
            elif m == "rainfall":
                wx[m] = sum(vals) * 4 / len(vals)  # 15-minute amounts -> the hour's total
            else:
                wx[m] = sum(vals) / len(vals)
        s.last_wx = wx
        quarantined = self._diagnose(c, t1)  # M5: look at everything that arrived this hour
        probes = {b: v for b, v in probes.items() if f"FS-{b}-soil_moisture" not in quarantined}
        if t0.astimezone(IST).hour == 23:  # the estate day is over: the daily estimators
            self._daily_catch_up(c, t0.astimezone(IST).date())
        n_events = len(s.soil.events)
        s.soil.predict(wx)
        s.soil.update(probes, t0)
        estimate = s.soil.estimate()
        s.diag.probe_biases(t1, {b: v["probe_bias"] for b, v in estimate.items()})
        self._write_alerts(c, s.diag)
        out = []
        for code, est in s.soil.estimate().items():
            for attr, (value, sd) in est.items():
                entity = (
                    f"block:{code}" if attr != "probe_bias" else f"sensor:FS-{code}-soil_moisture"
                )
                out.append((t1, entity, attr, value, sd, "estimated", None))
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                out,
            )
            for e in s.soil.events[n_events:]:
                cur.execute(
                    "INSERT INTO twin_events (time, entity, kind, amount, unit, status, detail)"
                    " VALUES (%s, %s, %s, %s, 'mm', 'open', %s)",
                    (
                        e["at"],
                        f"block:{e['block']}",
                        e["kind"],
                        e["mm"],
                        psycopg.types.json.Jsonb(
                            {"source": "soil-moisture probe vs the water balance"}
                        ),
                    ),
                )
        c.commit()
        s.stats["hours"] += 1
        s.stats["rows"] += len(out)
        s.stats["events"] += len(s.soil.events) - n_events

    # --- M5: sensor and station diagnosis -------------------------------------------------

    def _diagnose(self, c: psycopg.Connection, t1: datetime) -> set[str]:
        """Feed the diagnoser everything that arrived since it last looked (up to the end of
        this hour plus the arrival lag): readings, station status changes and the
        technicians' jobs. Returns the sensors / stations now quarantined."""
        s = self.s
        cut = t1 + ARRIVAL_LAG
        since = s.diag_seen or (t1 - timedelta(hours=1))
        if cut <= since:
            return s.diag.quarantined()
        rows = c.execute(
            "SELECT s.code, st.code, s.measurement, r.measured_at, r.received_at, r.value,"
            " r.battery_v FROM sensor_readings r JOIN sensors s ON s.id = r.sensor_id"
            " JOIN sensor_stations st ON st.id = s.station_id"
            " WHERE r.received_at > %s AND r.received_at <= %s",
            (since, cut),
        ).fetchall()
        statuses = c.execute(
            "SELECT st.code, e.status, e.occurred_at FROM station_status_events e"
            " JOIN sensor_stations st ON st.id = e.station_id"
            " WHERE e.occurred_at > %s AND e.occurred_at <= %s ORDER BY e.occurred_at",
            (since, cut),
        ).fetchall()
        jobs = [
            {"station": st, "sensor": sensor, "job": job}
            for st, sensor, job in c.execute(
                "SELECT st.code, s.code, j.job FROM sensor_service_log j"
                " JOIN sensor_stations st ON st.id = j.station_id"
                " LEFT JOIN sensors s ON s.id = j.sensor_id"
                " WHERE j.serviced_at > %s AND j.serviced_at <= %s ORDER BY j.serviced_at",
                (since, cut),
            )
        ]
        s.diag.observe(cut, [Reading(*r) for r in rows], statuses, jobs)
        f = getattr(s, "forecaster", None)
        if f is not None:  # M6: the learned detector's second opinion (a note, never an alert)
            m5 = {k[0].split(":", 1)[1] for k in s.diag.alerts if k[0].startswith("sensor:")}
            f.second_opinion(c, [(r[0], r[2], r[3], r[5]) for r in rows], m5, cut)
        for j in jobs:  # a recalibrated or new soil probe: the twin forgets its old bias
            sensor = j["sensor"] or ""
            if sensor.endswith("-soil_moisture") and j["job"] in ("recalibrate", "replace"):
                s.soil.reset_bias(sensor.split("-")[1])
        s.diag_seen = cut
        sp = getattr(s, "scouts", None)
        if sp is None:
            sp = s.scouts = ScoutProcessor()
        sp.process(c, cut)  # M8: the drone's and rover's detections, matched and calibrated
        return s.diag.quarantined()

    def _write_alerts(self, c: psycopg.Connection, book) -> None:
        with c.cursor() as cur:
            for a in book.pending_writes():
                entity, kind = a.key
                row = (
                    a.raised_at,
                    a.resolved_at,
                    entity,
                    kind,
                    a.category,
                    a.severity,
                    a.title[:160],
                    a.evidence,
                    a.quarantine,
                    psycopg.types.json.Jsonb(_jsonable(a.detail)),
                )
                if a.db_id is None:
                    a.db_id = cur.execute(
                        "INSERT INTO twin_alerts (raised_at, resolved_at, entity, kind, category,"
                        " severity, title, evidence, quarantine, detail) VALUES"
                        " (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                        row,
                    ).fetchone()[0]
                else:
                    cur.execute(
                        "UPDATE twin_alerts SET resolved_at = %s, severity = %s, evidence = %s,"
                        " quarantine = %s, detail = twin_alerts.detail || %s WHERE id = %s",
                        (
                            a.resolved_at,
                            a.severity,
                            a.evidence,
                            a.quarantine,
                            psycopg.types.json.Jsonb(_jsonable(a.detail)),
                            a.db_id,
                        ),
                    )
                a.dirty = False

    # --- once a day ------------------------------------------------------------------------

    def _daily_catch_up(self, c: psycopg.Connection, through: date) -> None:
        """Run the daily estimators for every finished day whose books the estate has
        written (its weather register row is the sign) -- in order, never skipping one:
        a day processed before its records arrive can't be redone."""
        s = self.s
        day = (s.daily_done + timedelta(days=1)) if s.daily_done else through
        while day <= through:
            if not c.execute("SELECT 1 FROM weather_register WHERE day = %s", (day,)).fetchone():
                return  # not written yet: wait (tick() comes back to it)
            self._daily(c, day)
            day += timedelta(days=1)

    def _daily(self, c: psycopg.Connection, day: date) -> None:
        s = self.s
        if s.daily_done is not None and day <= s.daily_done:
            return  # (already done, in the start-up replay)
        self._crop_days(c, day)
        self._livestock_day(c, day, wx_day=self._rain_today(c, day))
        reconcile_day(c, day)  # what it inferred vs what was asked for and written down
        s.entity_alerts.daily(c, day, s.soil, s.crop, s.livestock)  # M5b
        self._write_alerts(c, s.entity_alerts)
        s.inventory_alerts.daily(c, day, s.crop)  # M5c
        self._write_alerts(c, s.inventory_alerts)
        pt = getattr(s, "plants", None)
        if pt is None:
            pt = s.plants = PlantTwin()
        pt.daily(c, day)  # M8c: every bush's rust and borer, from all the observations
        # M6: tonight's forecasts (models trained on simulated seasons), and their alerts
        f = getattr(s, "forecaster", None)
        if f is None:
            f = s.forecaster = Forecaster()
        end = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=IST)
        f.daily(c, day, s.soil, s.crop, end)
        self._write_alerts(c, f.alerts)
        s.daily_done = day

    def _replay_days(self, now: datetime) -> None:
        """A fresh twin catches up with the books at once: the crop from its blossom, the
        herd and the apiary over the last few weeks -- through yesterday."""
        yesterday = now.astimezone(IST).date() - timedelta(days=1)
        with psycopg.connect(self.db_url) as c:
            first = c.execute(
                "SELECT min(milked_on) FROM milkings WHERE milked_on <= %s", (yesterday,)
            ).fetchone()[0]
            day = max(first or yesterday, yesterday - timedelta(days=REPLAY_DAYS))
            self._crop_days(c, day - timedelta(days=1))  # (the crop's season, up to there)
            s = self.s
            s.daily_done = day - timedelta(days=1)
            self._daily_catch_up(c, yesterday)
            c.commit()

    # --- the crop: once a day, from the estate's books ---------------------------------

    def _crop_days(self, c: psycopg.Connection, through: date) -> None:
        crop = self.s.crop
        if crop.day is None:  # fresh: replay the season's records from its blossom
            first = c.execute(
                "SELECT min(opened_on) FROM blossom_records WHERE opened_on > %s",
                (through - timedelta(days=SPINUP_DAYS),),
            ).fetchone()[0]
            crop.day = first or through
        while crop.day <= through:
            day = crop.day
            crop.run_day(day, self._block_tmean(c, day), self._crop_records(c, day))
            if day >= through - timedelta(days=1):  # (history isn't re-written as state)
                self._write_crop(c, day)

    def _block_tmean(self, c: psycopg.Connection, day: date) -> dict[str, float]:
        t0 = datetime.combine(day, datetime.min.time(), tzinfo=IST)
        rows = c.execute(
            "SELECT split_part(s.code, '-', 2), avg(r.value), count(*) FROM sensor_readings r"
            " JOIN sensors s ON s.id = r.sensor_id WHERE s.code LIKE 'FS-%%-air_temperature'"
            " AND r.quality = 'ok' AND r.measured_at >= %s AND r.measured_at < %s"
            " GROUP BY 1",
            (t0, t0 + timedelta(days=1)),
        ).fetchall()
        out = {b: float(t) for b, t, n in rows if n >= 48}
        mast = c.execute("SELECT tmean_c FROM weather_register WHERE day = %s", (day,)).fetchone()
        if mast is not None:  # no full day from a station: the register's mast reading
            solar, n = c.execute(
                "SELECT avg(r.value), count(*) FROM sensor_readings r JOIN sensors s"
                " ON s.id = r.sensor_id WHERE s.code = 'WX-CORE-solar_radiation'"
                " AND r.quality = 'ok' AND r.measured_at >= %s AND r.measured_at < %s",
                (t0, t0 + timedelta(days=1)),
            ).fetchone()
            sun = float(solar) if n >= 48 else None  # (else: the radiation normals)
            for b in BLOCKS:
                out.setdefault(b.code, block_from_mast(b.code, float(mast[0]), sun, day))
        return out  # (blocks still missing: climate normals)

    def _crop_records(self, c: psycopg.Connection, day: date) -> dict:
        def unit_rows(sql):
            return c.execute(
                f"SELECT b.code || '-' || t.variety, {sql} AND b.id = t.block_id", (day,)
            ).fetchall()

        return {
            "blossoms": unit_rows(
                "t.opened_pct FROM blossom_records t, blocks b WHERE t.opened_on = %s"
            ),
            "counts": unit_rows(
                "t.est_kg_per_bush FROM crop_counts t, blocks b WHERE t.counted_on = %s"
            ),
            "ripeness": unit_rows(
                "t.green, t.ripe, t.overripe FROM ripeness_counts t, blocks b"
                " WHERE t.scouted_on = %s"
            ),
            "register": unit_rows(
                "t.bushes_covered, t.picked_kg FROM picking_register t, blocks b"
                " WHERE t.picked_on = %s"
            ),
        }

    def _write_crop(self, c: psycopg.Connection, day: date) -> None:
        t = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=IST)
        rows = [
            (t, f"crop:{code}", attr, value, sd, "estimated", None)
            for code, est in self.s.crop.estimate(day).items()
            for attr, (value, sd) in est.items()
        ]
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                rows,
            )

    # --- cows and hives: once a day, from the herd book, milk book and hive records ------

    def _rain_today(self, c: psycopg.Connection, day: date) -> float:
        t0 = datetime.combine(day, datetime.min.time(), tzinfo=IST)
        total, n = c.execute(
            "SELECT coalesce(sum(r.value), 0), count(*) FROM sensor_readings r JOIN sensors s"
            " ON s.id = r.sensor_id WHERE s.code = 'WX-CORE-rainfall' AND r.quality = 'ok'"
            " AND r.measured_at >= %s AND r.measured_at < %s",
            (t0, t0 + timedelta(days=1)),
        ).fetchone()
        return float(total) * 96 / n if n else 0.0

    def _livestock_day(self, c: psycopg.Connection, day: date, wx_day: float) -> None:
        s = self.s
        f = s.livestock
        if f is None:
            f = s.livestock = LivestockFilter()
            for code, breed, born in c.execute(
                "SELECT code, breed, born_on FROM cattle WHERE status = 'active'"
            ):
                f.cow(code, breed, born)
            for code, kind, on in c.execute(  # the last calving / dry-off of each cow so far
                "SELECT DISTINCT ON (k.code) k.code, e.event_type, e.occurred_on"
                " FROM cattle_breeding_events e JOIN cattle k ON k.id = e.cow_id"
                " WHERE e.event_type IN ('calving', 'dry_off') AND e.occurred_on < %s"
                " ORDER BY k.code, e.occurred_on DESC",
                (day,),
            ):
                if code in f.cows and kind == "calving":
                    f.calved(code, on)
        for code, breed, born in c.execute(  # calves born today
            "SELECT code, breed, born_on FROM cattle WHERE born_on = %s", (day,)
        ):
            f.cow(code, breed, born)
        for code, kind in c.execute(
            "SELECT k.code, e.event_type FROM cattle_breeding_events e JOIN cattle k"
            " ON k.id = e.cow_id WHERE e.occurred_on = %s AND e.event_type IN"
            " ('calving', 'dry_off')",
            (day,),
        ):
            if code in f.cows:
                f.calved(code, day) if kind == "calving" else f.dried_off(code)
        n_events = len(f.events)
        litres = dict(
            c.execute(
                "SELECT k.code, sum(m.litres) FROM milkings m JOIN cattle k ON k.id = m.cattle_id"
                " WHERE m.milked_on = %s GROUP BY 1",
                (day,),
            ).fetchall()
        )
        f.milk_day(day, {k: float(v) for k, v in litres.items()})
        weighed = dict(
            c.execute(
                "SELECT k.code, h.weight_kg FROM cattle_health_events h JOIN cattle k"
                " ON k.id = h.cattle_id WHERE h.occurred_on = %s AND h.weight_kg IS NOT NULL",
                (day,),
            ).fetchall()
        )
        f.weight_day(day, {k: float(v) for k, v in weighed.items()})
        # hives
        opened = c.execute(
            "SELECT count(*) FROM blossom_records WHERE opened_on > %s AND opened_on <= %s",
            (day - timedelta(days=BLOOM_DAYS), day),
        ).fetchone()[0]
        bloom = min(opened / len(self.s.crop.units), 1.0)
        harvested = dict(
            c.execute(
                "SELECT h.code, sum(x.honey_kg) FROM honey_harvests x JOIN hives h"
                " ON h.id = x.hive_id WHERE x.harvested_on = %s GROUP BY 1",
                (day,),
            ).fetchall()
        )
        fed = dict(
            c.execute(
                "SELECT h.code, sum(x.sugar_kg) FROM hive_feedings x JOIN hives h"
                " ON h.id = x.hive_id WHERE x.fed_on = %s GROUP BY 1",
                (day,),
            ).fetchall()
        )
        f.hive_day(
            day,
            wx_day,
            bloom,
            {k: float(v) for k, v in harvested.items()},
            {k: float(v) for k, v in fed.items()},
        )
        for hive, frames, stores in c.execute(
            "SELECT h.code, i.frames, i.stores_kg FROM hive_inspections i JOIN hives h"
            " ON h.id = i.hive_id WHERE i.inspected_on = %s",
            (day,),
        ):
            f.inspect(hive, frames, stores)
        for (hive,) in c.execute(
            "SELECT h.code FROM bee_colonies b JOIN hives h ON h.id = b.hive_id"
            " WHERE b.ended_on = %s",
            (day,),
        ):
            f.colony_ended(hive)
        t = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=IST)
        rows = [
            (t, entity, attr, value, sd, "estimated", None)
            for entity, est in f.estimate(day).items()
            for attr, (value, sd) in est.items()
        ]
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                rows,
            )
            for cow in f.cows.values():  # an episode under way: its row grows with it
                e = cow.episode
                if e is not None and "id" in e:
                    cur.execute(
                        "UPDATE twin_events SET amount = %s, detail = detail || %s WHERE id = %s",
                        (e["amount"], psycopg.types.json.Jsonb({"days": e["days"]}), e["id"]),
                    )
            for e in f.events[n_events:]:
                cur.execute(
                    "INSERT INTO twin_events (time, entity, kind, amount, unit, status, detail)"
                    " VALUES (%s, %s, %s, %s, %s, 'open', %s) RETURNING id",
                    (
                        datetime.combine(e["at"], datetime.min.time(), tzinfo=IST),
                        e["entity"],
                        e["kind"],
                        e["amount"],
                        e["unit"],
                        psycopg.types.json.Jsonb(
                            {"source": "milk book vs her lactation curve", "days": e["days"]}
                        ),
                    ),
                )
                e["id"] = cur.fetchone()[0]

    def run(self, poll_s: float = 1.0) -> None:
        info = self.start(wait_s=DATA_WAIT_S)
        how = "fresh" if info["fresh"] else "resumed"
        print(
            f"twin: run {info['run_id']} {how}, from {info['from']}",
            flush=True,
        )
        try:
            while True:
                if not self.tick():
                    time.sleep(poll_s)
        finally:
            self.save()
