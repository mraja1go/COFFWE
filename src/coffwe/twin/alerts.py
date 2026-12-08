"""Entity alerts (twin side, Phase 4 M5b): what in the estate needs attention, and how soon.

Once a day, after the daily estimators, the twin looks at its own estimates (soil water,
crop, cows, hives) and the estate's records (health and breeding records, the maintenance
log) and raises alerts. Each alert says what, how soon, how sure, on what evidence -- and,
where there's an obvious job, the order you could send. Alerts resolve by themselves when
the evidence clears.

  blocks    drying toward the wilting point (days left, from the twin's own soil-water
            trend); rust weather (a week of warm, wet leaf hours on Arabica); cherry going
            over-ripe on the bushes (borer breeding ground, lost crop -- send pickers)
  cows      a milk drop under way; losing weight between weigh-ins; a vaccination or a
            pregnancy check overdue
  hives     stores heading below the danger line within a week; a weak colony
  machines  broken down -- urgent when it blocks the season's work (the pulper during the
            harvest, the pump in the dry season); service overdue; wear in the failure zone
"""

from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import psycopg

from coffwe.estate_data import BLOCKS
from coffwe.twin.diagnosis import Alert

IST = ZoneInfo("Asia/Kolkata")
DRY_WATCH, DRY_ACT, DRY_URGENT = 0.30, 0.15, 0.05  # available water (share of field capacity)
DRY_DAYS_ACT = 4  # ...or fewer days than this to the wilting point
RUST_WET_HOURS = 40  # warm (18-28 degC) leaf-wet hours in a week on an Arabica block
OVERRIPE_SHARE, OVERRIPE_MIN_KG = 0.4, 60  # of the cherry hanging
WEIGHT_LOSS = 0.05  # adult cows: 5% down between weigh-ins
PREG_CHECK_AFTER = timedelta(days=60)
HIVE_DANGER_KG, HIVE_WEAK_FRAMES, HIVE_HORIZON = 0.3, 2.5, 7  # (the keeper leaves 0.5 kg)
WEAR_ACT = 80.0  # % of the wear that makes a failure likely
SERVICE_EVERY = timedelta(days=365)
CRITICAL = {  # machine -> (months it blocks work in, what it blocks)
    "PULPER-01": ({11, 12, 1, 2, 3}, "pulping the harvest"),
    "PUMP-01": ({1, 2, 3, 4, 5}, "dry-season and blossom irrigation"),
    "PICKUP-01": ({11, 12, 1, 2, 3}, "taking the coffee to the curing works"),
    "POLY-01-CURTAIN": ({10, 11, 12, 1}, "keeping rain off the drying coffee"),
}


@dataclass
class AlertBook:
    alerts: dict = field(default_factory=dict)
    closed: list = field(default_factory=list)

    def raise_(self, key, category, severity, title, evidence, now, order=None, **detail):
        if order:
            detail["order"] = order
        a = self.alerts.get(key)
        if a is None:
            self.alerts[key] = Alert(key, category, severity, title, evidence, now, False, detail)
        elif (a.evidence, a.severity, a.title) != (evidence, severity, title):
            a.evidence, a.severity, a.title, a.detail, a.dirty = (
                evidence,
                severity,
                title,
                a.detail | detail,
                True,
            )

    def resolve(self, key, now, why):
        a = self.alerts.pop(key, None)
        if a is not None:
            a.resolved_at, a.dirty, a.detail = now, True, a.detail | {"resolved": why}
            self.closed.append(a)

    def keep_only(self, category: str, raised: set, now, why="no longer the case"):
        """Resolve this category's alerts that today's checks didn't raise again."""
        for key in [
            k for k, a in self.alerts.items() if a.category == category and k not in raised
        ]:
            self.resolve(key, now, why)

    def pending_writes(self) -> list[Alert]:
        out = [a for a in self.alerts.values() if a.dirty] + self.closed
        self.closed = []
        return out


@dataclass
class EntityAlerts(AlertBook):
    water_hist: dict = field(default_factory=dict)  # block -> [(day, available)]
    weight_hist: dict = field(default_factory=dict)  # cow -> [(day, kg)]
    stores_hist: dict = field(default_factory=dict)  # hive -> [(day, kg)]

    def daily(self, c: psycopg.Connection, day: date, soil, crop, livestock) -> None:
        now = datetime.combine(day + timedelta(days=1), time(0), tzinfo=IST)
        self._blocks(c, day, now, soil, crop)
        if livestock is not None:
            self._cows(c, day, now, livestock)
            self._hives(day, now, livestock)
        self._machines(c, day, now)

    # --- blocks -------------------------------------------------------------------------

    def _blocks(self, c, day, now, soil, crop) -> None:
        raised = set()
        est = soil.estimate()
        for b in BLOCKS:
            avail, sd = est[b.code]["available_water"]
            hist = self.water_hist.setdefault(b.code, [])
            hist.append((day, avail))
            del hist[:-8]
            rate = (hist[0][1] - avail) / max(len(hist) - 1, 1) if len(hist) >= 3 else 0.0
            days_left = avail / rate if rate > 1e-4 else None
            sev = (
                "urgent"
                if avail < DRY_URGENT
                else "act"
                if avail < DRY_ACT or (days_left is not None and days_left < DRY_DAYS_ACT)
                else "watch"
                if avail < DRY_WATCH
                else None
            )
            if sev:
                key = (f"block:{b.code}", "drying")
                raised.add(key)
                when = (
                    f"; at this rate the wilting point in ~{days_left:.0f} day(s)"
                    if days_left is not None
                    else ""
                )
                self.raise_(
                    key,
                    "block",
                    sev,
                    f"{b.code}: soil drying out",
                    f"available water {100 * avail:.0f}% (+-{200 * sd:.0f}) of field "
                    f"capacity{when}",
                    now,
                    order={"action": "irrigate", "block": b.code, "mm": 25},
                )
        # rust weather: warm, wet leaf hours in the last week, Arabica blocks
        rows = c.execute(
            "SELECT split_part(s.code, '-', 2), date_trunc('hour', r.measured_at) h,"
            " avg(r.value) FILTER (WHERE s.measurement = 'leaf_wetness') lw,"
            " avg(r.value) FILTER (WHERE s.measurement = 'air_temperature') t"
            " FROM sensor_readings r JOIN sensors s ON s.id = r.sensor_id"
            " WHERE s.code LIKE 'FS-%%' AND s.measurement IN ('leaf_wetness', 'air_temperature')"
            " AND r.quality = 'ok' AND r.measured_at >= %s AND r.measured_at < %s GROUP BY 1, 2",
            (now - timedelta(days=7), now),
        ).fetchall()
        wet: dict[str, int] = {}
        for block, _h, lw, t in rows:
            if lw is not None and t is not None and lw >= 50 and 18 <= t <= 28:
                wet[block] = wet.get(block, 0) + 1
        for b in BLOCKS:
            if b.plantings.get("AR") and wet.get(b.code, 0) >= RUST_WET_HOURS:
                key = (f"block:{b.code}", "rust weather")
                raised.add(key)
                self.raise_(
                    key,
                    "block",
                    "watch",
                    f"{b.code}: leaf-rust weather",
                    f"{wet[b.code]} warm leaf-wet hours in the last 7 days on Arabica; "
                    "scout the block, spray Bordeaux in the next dry break if rust shows",
                    now,
                )
        # cherry going over-ripe
        for code, e in crop.estimate(day).items():
            over, hanging = e["overripe_kg"][0], e["hanging_kg"][0]
            if hanging > OVERRIPE_MIN_KG and over / hanging > OVERRIPE_SHARE:
                block = code.split("-")[0]
                key = (f"crop:{code}", "over-ripe")
                raised.add(key)
                self.raise_(
                    key,
                    "block",
                    "act",
                    f"{code}: cherry going over-ripe",
                    f"~{over:.0f} kg over-ripe of ~{hanging:.0f} kg hanging "
                    f"({100 * over / hanging:.0f}%): falling soon, feeding berry borer",
                    now,
                    order={"action": "pick", "block": block, "pickers": 10},
                )
        self.keep_only("block", raised, now)

    # --- cows ---------------------------------------------------------------------------

    def _cows(self, c, day, now, lv) -> None:
        raised = set()
        for code, cow in lv.cows.items():
            ep = cow.episode
            if ep is not None:
                key = (f"animal:{code}", "milk drop")
                raised.add(key)
                self.raise_(
                    key,
                    "cow",
                    "act",
                    f"{code}: milk drop",
                    f"{ep['days']} day(s) below her normal ({ep['amount']:+.1f} L so far); "
                    "check her udder and temperature",
                    now,
                )
            if cow.weight is not None:
                hist = self.weight_hist.setdefault(code, [])
                if not hist or hist[-1][1] != round(cow.weight, 1):
                    hist.append((day, round(cow.weight, 1)))
                del hist[:-3]
                if (
                    len(hist) >= 2
                    and (day - cow.born_on).days > 700
                    and hist[-1][1] < (1 - WEIGHT_LOSS) * hist[-2][1]
                ):
                    key = (f"animal:{code}", "losing weight")
                    raised.add(key)
                    self.raise_(
                        key,
                        "cow",
                        "act",
                        f"{code}: losing weight",
                        f"{hist[-2][1]:.0f} -> {hist[-1][1]:.0f} kg between weigh-ins",
                        now,
                    )
        overdue = c.execute(
            "SELECT DISTINCT ON (k.code, h.subject) k.code, h.subject, h.next_due_on"
            " FROM cattle_health_events h JOIN cattle k ON k.id = h.cattle_id"
            " WHERE k.status = 'active' AND h.event_type IN ('vaccination', 'deworming')"
            " AND h.occurred_on <= %s ORDER BY k.code, h.subject, h.occurred_on DESC",
            (day,),
        ).fetchall()
        for code, subject, due in overdue:
            if due is not None and due < day:
                key = (f"animal:{code}", f"overdue: {subject}"[:32])
                raised.add(key)
                self.raise_(
                    key, "cow", "act", f"{code}: {subject} overdue", f"was due {due:%d %b %Y}", now
                )
        served = c.execute(
            "SELECT DISTINCT ON (k.code) k.code, e.event_type, e.occurred_on"
            " FROM cattle_breeding_events e JOIN cattle k ON k.id = e.cow_id"
            " WHERE e.event_type IN ('mating', 'pregnancy_check', 'calving')"
            " AND e.occurred_on <= %s ORDER BY k.code, e.occurred_on DESC",
            (day,),
        ).fetchall()
        for code, kind, on in served:
            if kind == "mating" and day - on > PREG_CHECK_AFTER + timedelta(days=7):
                key = (f"animal:{code}", "pregnancy check due")
                raised.add(key)
                self.raise_(
                    key,
                    "cow",
                    "watch",
                    f"{code}: pregnancy check overdue",
                    f"served {on:%d %b}; no check recorded after {PREG_CHECK_AFTER.days} days",
                    now,
                )
        self.keep_only("cow", raised, now)

    # --- hives --------------------------------------------------------------------------

    def _hives(self, day, now, lv) -> None:
        raised = set()
        for hive, h in lv.hives.items():
            stores, sd = float(h.stores.mean()), float(h.stores.std())
            hist = self.stores_hist.setdefault(hive, [])
            hist.append((day, stores))
            del hist[:-8]
            rate = (hist[-1][1] - hist[0][1]) / max(len(hist) - 1, 1) if len(hist) >= 3 else 0.0
            ahead = stores + rate * HIVE_HORIZON
            if ahead < HIVE_DANGER_KG:  # (expected stores; the +- goes in the evidence)
                key = (f"hive:{hive}", "stores low")
                raised.add(key)
                sev = "act" if stores < HIVE_DANGER_KG else "watch"
                self.raise_(
                    key,
                    "hive",
                    sev,
                    f"{hive}: stores running low",
                    f"~{stores:.2f} kg (+-{2 * sd:.2f}) now, ~{max(ahead, 0):.2f} kg in a week "
                    "at this rate; feed sugar syrup",
                    now,
                    order={"action": "hive", "do": "feed", "hive": hive, "kg": 1.0},
                )
            strength = float(h.strength.mean())
            if strength < HIVE_WEAK_FRAMES:
                key = (f"hive:{hive}", "weak")
                raised.add(key)
                self.raise_(
                    key,
                    "hive",
                    "watch",
                    f"{hive}: weak colony",
                    f"~{strength:.1f} frames of bees; weak colonies abscond more",
                    now,
                )
        self.keep_only("hive", raised, now)

    # --- machines -----------------------------------------------------------------------

    def _machines(self, c, day, now) -> None:
        raised = set()
        rows = c.execute(
            "SELECT DISTINCT ON (entity) entity, status, detail FROM entity_state"
            " WHERE entity LIKE 'asset:%%' AND time <= %s AND time > %s ORDER BY entity, time DESC",
            (now, now - timedelta(days=3)),
        ).fetchall()
        serviced = dict(
            c.execute(
                "SELECT a.code, max(e.occurred_on) FROM asset_events e"
                " JOIN assets a ON a.id = e.asset_id WHERE e.event_type = 'maintenance'"
                " AND e.occurred_on <= %s GROUP BY 1",
                (day,),
            ).fetchall()
        )
        for entity, status, detail in rows:
            code = entity.split(":", 1)[1]
            months, blocks = CRITICAL.get(code, (set(), ""))
            if status == "faulty":
                key = (entity, "broken down")
                raised.add(key)
                critical = day.month in months
                self.raise_(
                    key,
                    "machine",
                    "urgent" if critical else "act",
                    f"{code}: broken down",
                    f"out of action{'; it blocks ' + blocks if critical else ''}",
                    now,
                    order={"action": "service", "asset": code},
                )
                continue
            wear = float((detail or {}).get("wear_pct", 0) or 0)
            if wear >= WEAR_ACT:
                key = (entity, "wear")
                raised.add(key)
                self.raise_(
                    key,
                    "machine",
                    "act" if day.month in months else "watch",
                    f"{code}: due for service",
                    f"wear {wear:.0f}% of what makes a breakdown likely "
                    f"({detail.get('usage_since_service', 0):.0f} {detail.get('unit', '')} "
                    "since its last service)",
                    now,
                    order={"action": "service", "asset": code},
                )
            last = serviced.get(code)
            if code in CRITICAL and last is not None and day - last > SERVICE_EVERY:
                key = (entity, "service overdue")
                raised.add(key)
                self.raise_(
                    key,
                    "machine",
                    "watch",
                    f"{code}: yearly service overdue",
                    f"last serviced {last:%d %b %Y}",
                    now,
                    order={"action": "service", "asset": code},
                )
        self.keep_only("machine", raised, now)
