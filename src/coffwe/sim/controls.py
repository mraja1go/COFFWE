"""The control book: everything you (or the manager) change about the living estate.

Two kinds of hands act on the estate, and the book keeps them apart:

  nature  you playing the weather and the pests (simulator side): weather sliders,
          scenarios, a climate shift, a weather calendar, introduced outbreaks
  manage  the estate's management (twin side): standing policies, one-off orders,
          the fertilizer calendar -- what a real manager could actually do

Every control is a dated record -- what, which parameters, from when to when, who --
and the estate consults the book at the exact point each control acts (weather as each
hour is generated, policies when the manager decides, orders at the start of their day).
Nothing in the book = the estate behaves exactly as before (regression-tested).

A control can't change the past: its start is never earlier than the next hour the
estate will simulate (the estate runs two hours ahead of the clock for its sensors, so
a change you make now takes effect about two estate hours later).
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

# --- weather ------------------------------------------------------------------------------


@dataclass(frozen=True)
class WeatherMod:
    """A change to the weather, applied to each hour while it's active."""

    temp_c: float = 0.0  # added to air temperature
    rain_factor: float = 1.0  # rain multiplied by this
    rain_add_mm_day: float = 0.0  # extra rain per day, falling in the afternoon
    rain_hours: tuple[int, ...] = (13, 14, 15, 16, 17, 18)
    solar_factor: float = 1.0  # sunshine multiplied by this (cloud < 1 < clear)
    wind_factor: float = 1.0
    humidity_pct: float = 0.0  # added to relative humidity

    def apply(self, wx: dict[str, float], hour: int) -> dict[str, float]:
        out = dict(wx)
        out["air_temperature"] = wx["air_temperature"] + self.temp_c
        rain = wx["rainfall"] * self.rain_factor
        if self.rain_add_mm_day and hour in self.rain_hours:
            rain += self.rain_add_mm_day / len(self.rain_hours)
        out["rainfall"] = rain
        solar = wx["solar_radiation"] * self.solar_factor
        rh = wx["relative_humidity"] + self.humidity_pct
        if rain > 0.5 > wx["rainfall"]:  # rain where there was none: cloud and damp air
            solar *= 0.4
            rh = max(rh, 92.0)
        out["solar_radiation"] = max(solar, 0.0)
        out["relative_humidity"] = min(max(rh, 5.0), 100.0)
        out["wind_speed"] = wx["wind_speed"] * self.wind_factor
        return out


# Scenario presets: (description, the change, default length in days)
SCENARIOS: dict[str, tuple[str, WeatherMod, int]] = {
    "drought": (
        "No rain, hotter, drier air, bright sun",
        WeatherMod(temp_c=1.5, rain_factor=0.0, solar_factor=1.1, humidity_pct=-15),
        30,
    ),
    "failed_monsoon": (
        "A third of the usual rain, warmer",
        WeatherMod(temp_c=1.0, rain_factor=0.3, solar_factor=1.15, humidity_pct=-8),
        60,
    ),
    "heavy_monsoon": (
        "Two and a half times the rain, dull and damp",
        WeatherMod(temp_c=-0.5, rain_factor=2.5, solar_factor=0.7, humidity_pct=5),
        30,
    ),
    "cloudburst": (
        "150 mm in three hours",
        WeatherMod(rain_add_mm_day=150, rain_hours=(15, 16, 17), solar_factor=0.4, humidity_pct=10),
        1,
    ),
    "heat_wave": (
        "5 degC hotter, dry air",
        WeatherMod(temp_c=5.0, solar_factor=1.1, humidity_pct=-15),
        7,
    ),
    "storm": (
        "Gales and heavy rain",
        WeatherMod(wind_factor=4.0, rain_factor=2.0, rain_add_mm_day=40, solar_factor=0.5),
        2,
    ),
    "harvest_rain": (
        "Unseasonal afternoon showers at harvest",
        WeatherMod(rain_add_mm_day=20, humidity_pct=12, solar_factor=0.55),
        5,
    ),
}


def sliders_mod(p: dict) -> WeatherMod:
    """Live sliders: temperature +-degC, rain %, cloud %, wind %, humidity +-%."""
    cloud = float(p.get("cloud_pct", 0))  # 0 = as nature made it ... 100 = heavily overcast
    clear = float(p.get("clear_pct", 0))  # brighter than nature
    return WeatherMod(
        temp_c=float(p.get("temp_c", 0)),
        rain_factor=float(p.get("rain_pct", 100)) / 100,
        solar_factor=(1 - 0.75 * cloud / 100) * (1 + 0.25 * clear / 100),
        wind_factor=float(p.get("wind_pct", 100)) / 100,
        humidity_pct=float(p.get("humidity_pct", 0)),
    )


def climate_mod(p: dict) -> WeatherMod:
    """A standing shift: +degC and rain %."""
    return WeatherMod(
        temp_c=float(p.get("temp_c", 0)), rain_factor=float(p.get("rain_pct", 100)) / 100
    )


def plan_mod(p: dict) -> WeatherMod:
    """Weather calendar entries: rain on a day, a dry spell, a hot or stormy stretch."""
    what = p.get("what", "rain")
    if what == "rain":
        return WeatherMod(rain_add_mm_day=float(p.get("mm", 20)), humidity_pct=8, solar_factor=0.7)
    if what == "dry":
        return WeatherMod(rain_factor=0.0)
    if what in SCENARIOS:
        return SCENARIOS[what][1]
    raise ValueError(f"unknown weather plan entry {what!r}")


NATURE_KINDS = {
    "weather_sliders",
    "scenario",
    "climate_shift",
    "weather_plan",
    "outbreak",
    "sensor_fault",  # M5: break a sensor or station on purpose (the live feed applies it)
    "camera_fault",  # M8: a scouting machine's camera dirty or miscalibrated
}
# Orders that shape a whole day (irrigating, picking crews) run from the start of their
# day; the rest (sprays, servicing, hive work, replanting...) at the next simulated hour.
DAY_ORDERS = {"irrigate", "pick"}
ORDERS = DAY_ORDERS | {
    "spray",
    "glean",  # Phase 5: collect a block's fallen berries (the Pest brain's field hygiene)
    "service",
    "hive",
    "replant",
    "fertilize",
    "soil_test",
    "sensor_service",  # M5: a technician cleans / recalibrates / replaces / re-batteries
}
MANAGE_KINDS = {"policy", "order", "fertilizer_plan"}


# --- the book -----------------------------------------------------------------------------


@dataclass
class Control:
    id: int
    kind: str
    params: dict
    start: datetime
    end: datetime | None  # None = until cancelled
    created: datetime  # estate time it was made
    note: str = ""
    status: str = "active"  # active / done / cancelled
    result: dict = field(default_factory=dict)

    @property
    def side(self) -> str:
        return "nature" if self.kind in NATURE_KINDS else "manage"

    def active_at(self, t: datetime) -> bool:
        return self.status == "active" and self.start <= t and (self.end is None or t < self.end)

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "side": self.side,
            "params": self.params,
            "start": self.start.isoformat(),
            "end": self.end.isoformat() if self.end else None,
            "created": self.created.isoformat(),
            "note": self.note,
            "status": self.status,
            "result": self.result,
        }


class ControlBook:
    def __init__(self) -> None:
        self.controls: list[Control] = []
        self.next_id = 1
        self.unlogged: list[Control] = []  # created / changed, not yet in Postgres

    def add(
        self,
        kind: str,
        params: dict,
        start: datetime,
        end: datetime | None,
        now: datetime,
        note: str = "",
    ) -> Control:
        if kind not in NATURE_KINDS | MANAGE_KINDS:
            raise ValueError(f"unknown control kind {kind!r}")
        start = max(start, now)  # the past can't be changed
        if kind == "order":
            if params.get("action") not in ORDERS:
                raise ValueError(f"unknown order {params.get('action')!r}; one of {sorted(ORDERS)}")
            if params["action"] in DAY_ORDERS and (start.hour or start.minute):
                # a day's plan is made at dawn: an order for "today" after dawn runs tomorrow
                start = datetime.combine(
                    start.date() + timedelta(days=1), datetime.min.time(), tzinfo=start.tzinfo
                )
            end = None
        if end is not None and end <= start:
            raise ValueError("a control must end after it starts")
        if kind == "weather_sliders":  # one set of sliders at a time: the new one replaces
            for c in self.controls:
                if c.kind == "weather_sliders" and c.status == "active":
                    c.end, c.status = start, "done"
                    self.unlogged.append(c)
        c = Control(self.next_id, kind, dict(params), start, end, now, note)
        self.next_id += 1
        self.controls.append(c)
        self.unlogged.append(c)
        return c

    def cancel(self, cid: int, now: datetime) -> Control:
        c = self.get(cid)
        if c.status != "active":
            raise ValueError(f"control {cid} is already {c.status}")
        c.status = "cancelled"
        c.end = max(now, c.start)
        self.unlogged.append(c)
        return c

    def get(self, cid: int) -> Control:
        for c in self.controls:
            if c.id == cid:
                return c
        raise KeyError(cid)

    def active(self, t: datetime, kinds: set[str] | None = None) -> list[Control]:
        return [c for c in self.controls if c.active_at(t) and (kinds is None or c.kind in kinds)]

    def weather(self, t: datetime) -> list[WeatherMod]:
        mods = []
        for c in self.active(t, {"weather_sliders", "scenario", "climate_shift", "weather_plan"}):
            if c.kind == "weather_sliders":
                mods.append(sliders_mod(c.params))
            elif c.kind == "scenario":
                mods.append(SCENARIOS[c.params["name"]][1])
            elif c.kind == "climate_shift":
                mods.append(climate_mod(c.params))
            else:
                mods.append(plan_mod(c.params))
        return mods

    def due(self, kind: str, day: date) -> list[Control]:
        """One-off controls of `kind` whose start falls on `day` and haven't run yet."""
        return [
            c
            for c in self.controls
            if c.kind == kind and c.status == "active" and c.start.date() == day
        ]

    def pending(self, kind: str, t: datetime) -> list[Control]:
        """One-off controls of `kind` that have started by `t` and haven't run yet."""
        return [
            c for c in self.controls if c.kind == kind and c.status == "active" and c.start <= t
        ]

    def finish(self, c: Control, **result) -> None:
        c.status, c.result = "done", result
        self.unlogged.append(c)

    def expire(self, now: datetime) -> None:
        """Mark time-bounded controls whose window has passed as done (for the log)."""
        for c in self.controls:
            if c.status == "active" and c.end is not None and c.end <= now:
                c.status = "done"
                self.unlogged.append(c)

    def drain_unlogged(self) -> list[Control]:
        out, seen = [], set()
        for c in self.unlogged:
            if c.id not in seen:
                seen.add(c.id)
                out.append(c)
        self.unlogged = []
        return out


def window(start: datetime, days: float | None) -> tuple[datetime, datetime | None]:
    return start, (start + timedelta(days=days)) if days else None
