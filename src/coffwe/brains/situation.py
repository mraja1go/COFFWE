"""What the estate knows right now: the one picture every brain decides from.

Everything here comes from the database, as of the estate clock: the twin's estimates and
forecasts, its open alerts, the estate's records, the policies in force and the orders
already given. Never the simulator's truth. Parts are read only when a brain asks for them.
"""

from datetime import date, datetime, time, timedelta
from functools import cached_property
from zoneinfo import ZoneInfo

import psycopg

IST = ZoneInfo("Asia/Kolkata")


class Situation:
    def __init__(self, conn: psycopg.Connection, now: datetime) -> None:
        self.c = conn
        self.now = now.astimezone(IST)
        self.today: date = self.now.date()
        self.tomorrow: date = self.today + timedelta(days=1)

    def at(self, day: date, hour: int = 0) -> datetime:
        return datetime.combine(day, time(hour), tzinfo=IST)

    def rows(self, sql: str, args=()) -> list[tuple]:
        return self.c.execute(sql, args).fetchall()

    # --- standing rules -------------------------------------------------------------------

    @cached_property
    def policy(self) -> dict:
        """The policy in force now: the defaults, then every active policy control in order."""
        from coffwe.sim.policy import DEFAULTS

        pol = dict(DEFAULTS)
        for (params,) in self.rows(
            "SELECT params FROM control_log WHERE kind = 'policy' AND status = 'active'"
            " AND start_at <= %s AND (end_at IS NULL OR end_at > %s) ORDER BY control_id",
            (self.now, self.now),
        ):
            pol.update(params)
        return pol

    def level(self, brain: str) -> str:
        return str(self.policy.get(f"brain_{brain}", "off"))

    @cached_property
    def open_orders(self) -> list[dict]:
        """Orders still to be carried out (or carried out in the last day)."""
        return [
            {"id": i, "params": p, "start": s, "status": st}
            for i, p, s, st in self.rows(
                "SELECT control_id, params, start_at, status FROM control_log WHERE kind = 'order'"
                " AND (status IN ('active', 'pending') OR start_at > %s)",
                (self.now - timedelta(days=1),),
            )
        ]

    # --- the twin ---------------------------------------------------------------------------

    @cached_property
    def estimates(self) -> dict[str, dict[str, tuple[float, float | None]]]:
        """entity -> attribute -> (value, sd): the twin's latest estimate (last 3 days)."""
        out: dict = {}
        for e, a, v, sd in self.rows(
            "SELECT DISTINCT ON (entity, attribute) entity, attribute, value, sd FROM twin_state"
            " WHERE source = 'estimated' AND time <= %s AND time > %s"
            " ORDER BY entity, attribute, time DESC",
            (self.now, self.now - timedelta(days=3)),
        ):
            out.setdefault(e, {})[a] = (float(v), None if sd is None else float(sd))
        return out

    def estimate(self, entity: str, attr: str) -> tuple[float, float | None] | None:
        return self.estimates.get(entity, {}).get(attr)

    @cached_property
    def forecasts(self) -> dict[str, list[dict]]:
        """model -> rows of each model's latest forecasts."""
        out: dict = {}
        for m, e, t, v, lo, hi, d in self.rows(
            # (each model's own latest night: the hourly second opinion would otherwise hide the
            # nightly forecasts behind today's date)
            "SELECT model, entity, target_day, value, lo, hi, detail FROM twin_forecasts"
            " WHERE (model, made_on) IN (SELECT model, max(made_on) FROM twin_forecasts"
            " WHERE made_on <= %s GROUP BY model)",
            (self.today,),
        ):
            out.setdefault(m, []).append(
                {"entity": e, "day": t, "value": float(v), "lo": lo, "hi": hi, "detail": d or {}}
            )
        return out

    def forecast(self, model: str, entity: str | None = None) -> list[dict]:
        return sorted(
            (r for r in self.forecasts.get(model, []) if entity is None or r["entity"] == entity),
            key=lambda r: r["day"],
        )

    @cached_property
    def alerts(self) -> list[dict]:
        return [
            {"entity": e, "kind": k, "severity": s, "title": t, "evidence": ev}
            for e, k, s, t, ev in self.rows(
                "SELECT entity, kind, severity, title, evidence FROM twin_alerts"
                " WHERE resolved_at IS NULL AND raised_at <= %s",
                (self.now,),
            )
        ]

    # --- the estate's records ------------------------------------------------------------------

    def rain_mm(self, days: int) -> float:
        """Rain at the mast over the last `days` days (the weather register)."""
        (v,) = self.rows(
            "SELECT coalesce(sum(rain_mm), 0) FROM weather_register WHERE day > %s AND day <= %s",
            (self.today - timedelta(days=days), self.today),
        )[0]
        return float(v)

    @cached_property
    def reservoir_level(self) -> float | None:
        """The reservoir's latest level reading (metres of depth)."""
        r = self.rows(
            "SELECT r.value FROM sensor_readings r JOIN sensors s ON s.id = r.sensor_id"
            " WHERE s.code = 'RES-01-water_level' AND r.received_at <= %s AND r.quality = 'ok'"
            " ORDER BY r.measured_at DESC LIMIT 1",
            (self.now,),
        )
        return float(r[0][0]) if r else None

    @cached_property
    def reservoir_m3(self) -> float | None:
        """Water in the reservoir, from the level probe and the reservoir's rating curve (its
        shape, which the estate knows: depth = max depth x (volume / capacity) ** 0.6)."""
        from coffwe.sim.hydrology import RESERVOIR_CAPACITY_M3, RESERVOIR_MAX_DEPTH_M

        level = self.reservoir_level
        if level is None:
            return None
        frac = max(0.0, min(1.0, level / RESERVOIR_MAX_DEPTH_M)) ** (1 / 0.6)
        return frac * RESERVOIR_CAPACITY_M3

    def pickers_available(self, day: date) -> int:
        """Pickers who could work on `day`: on the latest muster, not sick or on leave, and
        `day` a picking day (the policy's picking days, not the weekly day off)."""
        pol = self.policy
        if day.weekday() not in set(pol.get("picking_days", [0, 1, 2, 3, 4, 5])):
            return 0
        if day.weekday() == int(pol.get("weekly_day_off", 6)):
            return 0
        st = self.workers_by_status.get("picker", {})
        n = sum(v for k, v in st.items() if k not in ("sick", "on leave"))
        cap = pol.get("max_pickers")
        return min(n, int(cap)) if cap else n

    @cached_property
    def workers_by_status(self) -> dict[str, dict[str, int]]:
        """role -> status -> count, on the latest daily muster."""
        out: dict = {}
        for role, st, n in self.rows(
            "SELECT w.role, e.status, count(*) FROM entity_state e JOIN workers w"
            " ON e.entity = 'worker:' || w.code WHERE e.time = (SELECT max(time) FROM entity_state"
            " WHERE entity LIKE 'worker:%%' AND time <= %s) GROUP BY 1, 2",
            (self.now,),
        ):
            out.setdefault(role, {})[st] = n
        return out
