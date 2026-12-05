"""The twin service: the estate's current state, rebuilt continuously "as of" estate_now().

M1 scope -- the *observed* twin: for every sensor, station, block and the estate as a
whole, the latest trustworthy information and how fresh it is. M2+ replaces "last
observed value" with physics-informed estimates (same interfaces, richer `source`).

Two rules keep the twin honest:

* **As-of, by arrival.** A snapshot at sim time T only uses readings that had
  *arrived* by T (received_at <= T), not merely been measured by then -- during a
  replay the database already holds late bursts that haven't "happened" yet.
* **Model fingerprint.** The twin's physics is the simulator's own code. Its hash is
  recorded per twin run; if it changes (new calibration, new model), the twin's
  history is cleared and rebuilt instead of silently mixing two models' beliefs.
"""

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg

from coffwe.estate_data import BLOCKS, STATIONS

SIM_DIR = Path(__file__).resolve().parents[1] / "sim"
PHYSICS_MODULES = [
    "climate.py",
    "weather.py",
    "soil.py",
    "coffee.py",
    "pests.py",
    "livestock.py",
    "harvest.py",
    "hydrology.py",
    "plants.py",
    "entities.py",
    "machines.py",
]
STALE_AFTER = timedelta(minutes=45)  # 3 missed 15-minute reports
LOOKBACK = timedelta(days=3)


def model_fingerprint() -> str:
    """sha256 over the simulator's physics code + the estate data it's parameterised by."""
    h = hashlib.sha256()
    for name in PHYSICS_MODULES:
        h.update((SIM_DIR / name).read_bytes())
    h.update((SIM_DIR.parent / "estate_data.py").read_bytes())
    return h.hexdigest()


LATEST_READINGS = """
SELECT DISTINCT ON (r.sensor_id)
       s.code, st.code, s.measurement, s.unit, r.measured_at, r.value, r.quality, r.battery_v
FROM sensor_readings r
JOIN sensors s ON s.id = r.sensor_id
JOIN sensor_stations st ON st.id = s.station_id
WHERE r.measured_at <= %(t)s AND r.received_at <= %(t)s
  AND r.measured_at > %(t)s - %(lookback)s
ORDER BY r.sensor_id, r.measured_at DESC
"""

STATION_STATUS = """
SELECT DISTINCT ON (e.station_id) st.code, e.status, e.occurred_at
FROM station_status_events e JOIN sensor_stations st ON st.id = e.station_id
WHERE e.occurred_at <= %(t)s
ORDER BY e.station_id, e.occurred_at DESC
"""

ESTATE_SUMMARY = """
SELECT
  (SELECT coalesce(sum(cherry_kg), 0) FROM harvest_batches
    WHERE harvested_on <= %(d)s AND harvested_on > %(d)s - 200),
  (SELECT count(*) FROM harvest_batches WHERE harvested_on = %(d)s),
  (SELECT coalesce(sum(litres), 0) FROM milkings WHERE milked_on = %(d)s),
  (SELECT count(*) FROM hive_overview WHERE colony_id IS NOT NULL),
  (SELECT count(*) FROM hive_overview),
  (SELECT coalesce(sum(honey_kg), 0) FROM honey_harvests
    WHERE harvested_on <= %(d)s AND harvested_on > %(d)s - 365),
  (SELECT count(*) FROM cattle WHERE born_on <= %(d)s AND status = 'active')
"""


@dataclass
class TwinService:
    db_url: str
    state: dict = field(default_factory=dict)
    run_id: int | None = None
    _last_persisted_hour: datetime | None = None

    # --- lifecycle -----------------------------------------------------------------

    def start(self) -> dict:
        fp = model_fingerprint()
        with psycopg.connect(self.db_url) as c:
            prev = c.execute(  # (its own runs: the estimators keep their own, M4)
                "SELECT model_fingerprint FROM twin_runs WHERE notes IS DISTINCT FROM"
                " 'twin estimators started' ORDER BY id DESC LIMIT 1"
            ).fetchone()
            resync = prev is not None and prev[0] != fp
            if resync:  # the physics changed: beliefs formed by the old models are invalid
                c.execute("DELETE FROM twin_state WHERE source = 'observed'")
            self.run_id = c.execute(
                "INSERT INTO twin_runs (started_at, model_fingerprint, resynced, notes)"
                " VALUES (%s, %s, %s, %s) RETURNING id",
                (
                    datetime.now(UTC),
                    fp,
                    resync,
                    "model changed: twin state rebuilt" if resync else None,
                ),
            ).fetchone()[0]
        return {"run_id": self.run_id, "fingerprint": fp, "resynced": resync}

    def estate_now(self) -> datetime:
        with psycopg.connect(self.db_url) as c:
            return c.execute("SELECT estate_now()").fetchone()[0]

    # --- the twin's picture of the estate ------------------------------------------

    def snapshot(self, t: datetime) -> dict:
        with psycopg.connect(self.db_url) as c:
            p = {"t": t, "lookback": LOOKBACK}
            readings = c.execute(LATEST_READINGS, p).fetchall()
            status = c.execute(STATION_STATUS, p).fetchall()
            clock = c.execute("SELECT sim_time, speed, running FROM estate_clock").fetchone()
            day = c.execute(
                "SELECT (%s::timestamptz AT TIME ZONE 'Asia/Kolkata')::date", (t,)
            ).fetchone()[0]
            # hive_overview is "as of" estate_today(): evaluate it at the snapshot's day.
            summary = c.execute(ESTATE_SUMMARY, {"d": day}).fetchone()

        sensors, by_station = {}, {}
        for code, st, measurement, unit, measured_at, value, quality, battery in readings:
            age = t - measured_at
            sensors[code] = {
                "station": st,
                "measurement": measurement,
                "unit": unit,
                "value": value,
                "quality": quality,
                "measured_at": measured_at.isoformat(),
                "age_minutes": round(age.total_seconds() / 60, 1),
                "stale": age > STALE_AFTER,
            }
            s = by_station.setdefault(st, {"battery_v": battery, "last_seen": measured_at})
            if measured_at > s["last_seen"]:
                s.update(battery_v=battery, last_seen=measured_at)
        status_of = {code: (state, when) for code, state, when in status}

        stations = {}
        for st in STATIONS:
            seen = by_station.get(st.code)
            state, since = status_of.get(st.code, ("unknown", None))
            age = (t - seen["last_seen"]) if seen else None
            stations[st.code] = {
                "type": st.station_type,
                "site": st.site_code,
                "status": state,
                "status_since": since.isoformat() if since else None,
                "battery_v": seen["battery_v"] if seen else None,
                "last_seen": seen["last_seen"].isoformat() if seen else None,
                "age_minutes": round(age.total_seconds() / 60, 1) if age else None,
                "health": (
                    "no data"
                    if seen is None
                    else "stale"
                    if age > STALE_AFTER
                    else "offline"
                    if state == "offline"
                    else "ok"
                ),
            }

        def value(sensor_code):
            s = sensors.get(sensor_code)
            return None if s is None or s["quality"] != "ok" else s["value"]

        blocks = {}
        for b in BLOCKS:
            fs = f"FS-{b.code}"
            blocks[b.code] = {
                m: value(f"{fs}-{m}")
                for m in (
                    "soil_moisture",
                    "soil_temperature",
                    "leaf_wetness",
                    "air_temperature",
                    "relative_humidity",
                )
            } | {"station_health": stations[fs]["health"]}

        weather = {
            m: value(f"WX-CORE-{m}")
            for m in (
                "air_temperature",
                "relative_humidity",
                "rainfall",
                "wind_speed",
                "solar_radiation",
                "barometric_pressure",
            )
        }
        harvest_t, batches_today, milk_today, hives_occ, hives, honey, herd = summary
        corridor = {f"CORR-0{i}": value(f"CORR-0{i}-motion_events") for i in range(1, 5)}
        return {
            "as_of": t.isoformat(),
            "clock": {"sim_time": clock[0].isoformat(), "speed": clock[1], "running": clock[2]}
            if clock
            else None,
            "weather": weather,
            "water": {
                "reservoir_level_m": value("RES-01-water_level"),
                "stream2_flow_ls": value("STR2-01-stream_flow"),
                "drying_yard_raining": value("DRY-01-rain_detected"),
            },
            "corridor_motion_last_15min": corridor,
            "estate": {
                "season_cherry_kg": float(harvest_t),
                "batches_today": batches_today,
                "milk_today_l": float(milk_today),
                "hives_occupied": hives_occ,
                "hives": hives,
                "honey_last_year_kg": float(honey),
                "herd": herd,
            },
            "blocks": blocks,
            "stations": stations,
            "sensors": sensors,
        }

    def persist(self, snap: dict) -> int:
        """Record the twin's belief (observed state) at a sim-hour boundary."""
        t = datetime.fromisoformat(snap["as_of"])
        rows = []
        for code, s in snap["sensors"].items():
            rows.append(
                (
                    t,
                    f"sensor:{code}",
                    s["measurement"],
                    s["value"],
                    None,
                    "observed",
                    s["age_minutes"],
                )
            )
        for code, b in snap["blocks"].items():
            for attr, v in b.items():
                if isinstance(v, float | int) and not isinstance(v, bool):
                    rows.append((t, f"block:{code}", attr, float(v), None, "observed", None))
        with psycopg.connect(self.db_url) as c, c.cursor() as cur:
            cur.executemany(
                "INSERT INTO twin_state (time, entity, attribute, value, sd, source, age_minutes)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                rows,
            )
        return len(rows)

    def tick(self) -> dict:
        """Refresh the live state; persist it whenever a new sim hour has begun."""
        now = self.estate_now()
        self.state = self.snapshot(now)
        hour = now.replace(minute=0, second=0, microsecond=0)
        if self._last_persisted_hour is None or hour > self._last_persisted_hour:
            self.persist(self.snapshot(hour))
            self._last_persisted_hour = hour
        return self.state


def to_json(obj) -> str:
    return json.dumps(obj, default=str, separators=(",", ":"))
