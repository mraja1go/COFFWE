"""Processing the scouting machines' detections before the twin uses them (Phase 4 M8).

Raw detections arrive in plant_detections as the devices sent them. Nothing reaches the
twin's estimates until this stage has:

  1. matched   each detection to a bush. The rover reads tags (checked against the estate's
               plant list); the drone gives a GPS position, matched to the nearest coffee bush
               within 1.5 m. When two bushes are almost equally near, the match is kept with
               less confidence ("ambiguous").
  2. de-duplicated  one observation per bush, device and day (the most confident).
  3. thresholded    a rust grade below 0.3 confidence isn't used (the bush still counts as
               seen, alive or dead).
  4. calibrated     where a person scouted the same bush within 3 days, the machine's grade is
               compared with theirs. Each device and grade keeps a running agreement rate; a
               detection's confidence becomes that agreement (blended with a prior while
               there's little overlap). Human scouts are the reference -- imperfect, but
               they're the estate's own standard.

What survives goes into plant_observations, tagged with who saw it (the device) and how sure,
beside the human scouts' records. Each raw detection is marked with what became of it.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np
import psycopg

MATCH_M = 1.5
AMBIGUOUS_M = 0.3
MIN_CONFIDENCE = 0.3
CALIBRATION_DAYS = 3
PRIOR_N = 20  # pseudo-observations behind the starting agreement rates
PRIOR = {"drone": 0.6, "rover": 0.85}


@dataclass
class ScoutProcessor:
    seen_until: datetime | None = None
    written: dict = field(default_factory=dict)  # (tag, day, device) -> True, recent days only
    agree: dict = field(default_factory=dict)  # (kind, grade) -> [agreements, comparisons]
    stats: dict = field(
        default_factory=lambda: {
            "received": 0,
            "used": 0,
            "unmatched": 0,
            "ambiguous": 0,
            "duplicate": 0,
            "low": 0,
            "calibration_pairs": 0,
        }
    )

    def __getstate__(self):  # (the plant index is rebuilt from the database, not saved)
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def _plants(self, c: psycopg.Connection):
        if getattr(self, "_tree", None) is None:
            from scipy.spatial import cKDTree

            rows = c.execute(
                "SELECT code, x, y, attrs->>'species' FROM world_entities WHERE kind = 'plant'"
            ).fetchall()
            self._tags = {r[0] for r in rows}
            coffee = [(r[0], r[1], r[2]) for r in rows if r[3] in ("AR", "RB")]
            self._coffee_tags = np.array([t for t, _, _ in coffee])
            self._tree = cKDTree(np.array([(x, y) for _, x, y in coffee])) if coffee else None
        return self._tree

    def confidence(self, kind: str, grade: int | None, device_conf: float) -> float:
        if grade is None:
            return device_conf
        a, n = self.agree.get((kind, grade), (0, 0))
        rate = (a + PRIOR[kind] * PRIOR_N) / (n + PRIOR_N)
        return float(np.clip(0.5 * rate + 0.5 * device_conf, 0, 1))

    def process(self, c: psycopg.Connection, until: datetime) -> int:
        since = self.seen_until or (until - timedelta(hours=2))
        if until <= since:
            return 0
        rows = c.execute(
            "SELECT device, seq, kind, measured_at, tag, x, y, dead, rust_class, defoliation,"
            " stress, bored_of_30, ripe_of_50, confidence FROM plant_detections"
            " WHERE received_at > %s AND received_at <= %s ORDER BY confidence DESC",
            (since, until),
        ).fetchall()
        self.seen_until = until
        if not rows:
            return 0
        tree = self._plants(c)
        self.stats["received"] += len(rows)
        out, marks = [], []
        from zoneinfo import ZoneInfo

        ist = ZoneInfo("Asia/Kolkata")
        xy = np.array([(r[5], r[6]) for r in rows])
        near = tree.query(xy, k=2) if tree is not None else None
        for i, (device, seq, kind, at, tag, *_rest) in enumerate(rows):
            _x, _y, dead, grade, defol, stress, bored, ripe50, conf = _rest
            day = at.astimezone(ist).date()
            status = "used"
            if tag is not None:
                matched = tag if tag in self._tags else None
            elif near is not None and near[0][i][0] <= MATCH_M:
                matched = str(self._coffee_tags[near[1][i][0]])
                if near[0][i][1] - near[0][i][0] < AMBIGUOUS_M:
                    conf *= 0.8
                    self.stats["ambiguous"] += 1
            else:
                matched = None
            if matched is None:
                status = "unmatched"
            elif (matched, day, device) in self.written:
                status = "duplicate"
            elif conf < MIN_CONFIDENCE and not dead:
                status, grade = "low", None
            if status in ("used", "low"):
                self.written[(matched, day, device)] = True
                out.append(
                    (
                        day,
                        matched,
                        device,
                        "dead" if dead else "alive",
                        grade,
                        bored,
                        kind,
                        self.confidence(kind, grade, conf),
                        ripe50,
                        defol,
                        stress,
                    )
                )
            self.stats[status] += 1
            marks.append((status, matched, device, seq))
        with c.cursor() as cur:
            cur.executemany(
                "INSERT INTO plant_observations (day, tag, observer, seen, rust_class, bored_of_30,"
                " source, confidence, ripe_of_50, defoliation, stress)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                out,
            )
            cur.executemany(
                "UPDATE plant_detections SET status = %s, matched_tag = %s"
                " WHERE device = %s AND seq = %s",
                marks,
            )
        self._calibrate(c, out)
        cutoff = until.astimezone(ist).date() - timedelta(days=8)
        self.written = {k: v for k, v in self.written.items() if k[1] >= cutoff}
        return len(out)

    def _calibrate(self, c: psycopg.Connection, out: list[tuple]) -> None:
        """Machine grade vs a person's grade of the same bush within a few days."""
        graded = [(r[0], r[1], r[6], r[4]) for r in out if r[4] is not None]
        if not graded:
            return
        tags = list({t for _, t, _, _ in graded})
        days = [d for d, _, _, _ in graded]
        human: dict = {}
        for tag, day, cls in c.execute(
            "SELECT tag, day, rust_class FROM plant_observations WHERE source = 'person'"
            " AND rust_class IS NOT NULL AND tag = ANY(%s) AND day BETWEEN %s AND %s",
            (
                tags,
                min(days) - timedelta(days=CALIBRATION_DAYS),
                max(days) + timedelta(days=CALIBRATION_DAYS),
            ),
        ):
            human.setdefault(tag, []).append((day, cls))
        for day, tag, kind, grade in graded:
            for hday, hcls in human.get(tag, []):
                if abs((hday - day).days) <= CALIBRATION_DAYS:
                    a, n = self.agree.get((kind, grade), (0, 0))
                    self.agree[(kind, grade)] = (a + int(hcls == grade), n + 1)
                    self.stats["calibration_pairs"] += 1
                    break

    def summary(self) -> dict:
        return {
            "stats": dict(self.stats),
            "agreement": {
                f"{k}:{g}": {"rate": a / n if n else None, "pairs": n}
                for (k, g), (a, n) in sorted(self.agree.items())
            },
        }
