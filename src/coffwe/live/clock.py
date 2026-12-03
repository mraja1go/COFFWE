"""The live estate's clock: estate time runs at `speed` x real time, and can pause.

The clock is an *anchor*: "at wall-clock instant W the estate time was S, running at
speed X". Anyone can compute the estate's now from it -- this process, and Postgres
(the estate_clock row + estate_now(), as in Phase 3), so the twin, ingestion and the
web app all agree on "now" without asking this process.
"""

import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import psycopg

from coffwe.feed.ingest import UPSERT_CLOCK

MAX_SPEED = 86_400.0  # a day per second: far enough for "see what happens next season"


@dataclass
class LiveClock:
    anchor_sim: datetime  # estate time at the anchor (tz-aware)
    anchor_wall: float  # wall-clock seconds at the anchor
    speed: float = 1.0
    running: bool = True

    @classmethod
    def starting_at(cls, sim: datetime, speed: float = 1.0, running: bool = True) -> LiveClock:
        return cls(sim, time.time(), speed, running)

    def now(self, wall: float | None = None) -> datetime:
        if not self.running:
            return self.anchor_sim
        elapsed = (time.time() if wall is None else wall) - self.anchor_wall
        return self.anchor_sim + timedelta(seconds=elapsed * self.speed)

    def set(
        self, speed: float | None = None, running: bool | None = None, sim: datetime | None = None
    ) -> None:
        """Change speed / pause / jump, re-anchoring at the current instant."""
        wall = time.time()
        self.anchor_sim = sim if sim is not None else self.now(wall)
        self.anchor_wall = wall
        if speed is not None:
            if not 0 < speed <= MAX_SPEED:
                raise ValueError(f"speed must be in (0, {MAX_SPEED:g}]")
            self.speed = float(speed)
        if running is not None:
            self.running = running

    def publish(self, db_url: str) -> None:
        """Mirror the anchor into Postgres (estate_clock), so estate_now() agrees."""
        with psycopg.connect(db_url) as c:
            c.execute(UPSERT_CLOCK, (self.anchor_sim, self.anchor_wall, self.speed, self.running))

    def as_dict(self) -> dict:
        return {
            "sim_time": self.now().isoformat(),
            "speed": self.speed,
            "running": self.running,
            "wall": datetime.now(UTC).isoformat(),
        }
