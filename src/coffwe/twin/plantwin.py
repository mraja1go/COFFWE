"""The per-plant twin (Phase 4 M8c): what the twin believes about every coffee bush.

With people scouting two rows a block a week, the twin could only know blocks. With the drone
seeing every bush weekly and the rover grading the suspicious ones close up, it can hold a
belief about each bush:

  rust   a probability for each grade (0 none ... 3 severe). Each day the belief drifts the
         way rust does -- slowly worse, faster next to infected neighbours, and spreads a
         little to the neighbours (spores travel a few metres) -- then every observation of
         the bush that day sharpens it: the grade the observer reported, weighted by how sure
         that observer is (a person's or the rover's close look counts for much more than the
         drone's view through the shade).
  borer  a Beta belief about the share of berries bored, from the bored-of-30 counts (people
         and the rover); it relaxes back towards the block's level when nobody looks.

Graded against each bush's truth in the app (Twin -> Score -> Plants).
"""

from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import psycopg
from scipy.sparse import csr_matrix, diags

UP_PER_DAY = (0.004, 0.006, 0.006)  # chance a bush's rust moves up a grade, from grade 0, 1, 2
DOWN_PER_DAY = (0.0, 0.004, 0.003, 0.002)  # ...and recovers a grade (new leaves, sprays)
NEIGHBOUR_PRESSURE = 4.0  # how much infected neighbours speed up the climb from grade 0
SPREAD = 0.02  # share of each bush's belief mixed with its neighbours' each day
NEIGHBOUR_M = 6.0
PRIOR = np.array([0.85, 0.10, 0.04, 0.01])
SOURCE_CONF = {"person": 0.75, "rover": 0.88, "drone": 0.5}  # (if an observation has none)
BORER_PRIOR = (1.0, 30.0)
BORER_FORGET = 0.97  # per day, towards the prior
BLOCK_WINDOW_DAYS = 14
BLOCK_PULL = 0.08  # per day: each bush's belief drawn towards its block's recent graded mix
BLOCK_PRIOR_N = 10.0
DRONE_CLEAN_CONF = 0.6  # a drone's "no rust" only counts from a clear view (open canopy)


@dataclass
class PlantTwin:
    tags: np.ndarray | None = None
    p: np.ndarray | None = None  # (n, 4) rust grade probabilities
    a: np.ndarray | None = None  # borer Beta(a, b)
    b: np.ndarray | None = None
    dead: np.ndarray | None = None
    last_seen: dict = field(default_factory=dict)  # tag -> (day, sources)
    unit_hist: dict = field(default_factory=dict)  # "B4-AR" -> [(day, grade counts)]
    day: date | None = None

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def _setup(self, c: psycopg.Connection) -> None:
        from scipy.spatial import cKDTree

        rows = c.execute(
            "SELECT code, x, y, attrs->>'species' FROM world_entities WHERE kind = 'plant'"
            " AND attrs->>'species' IN ('AR', 'RB') ORDER BY code"
        ).fetchall()
        if self.tags is None or len(self.tags) != len(rows):
            n = len(rows)
            self.tags = np.array([r[0] for r in rows])
            self.p = np.tile(PRIOR, (n, 1))
            self.a, self.b = np.full(n, BORER_PRIOR[0]), np.full(n, BORER_PRIOR[1])
            self.dead = np.zeros(n, dtype=bool)
        xy = np.array([(r[1], r[2]) for r in rows])
        unit = np.array([r[0].rsplit("-", 1)[0] for r in rows])  # "B4-AR"
        pairs = cKDTree(xy).query_pairs(NEIGHBOUR_M, output_type="ndarray")
        same = unit[pairs[:, 0]] == unit[pairs[:, 1]]
        i, j = pairs[same, 0], pairs[same, 1]
        n = len(rows)
        w = csr_matrix((np.ones(2 * len(i)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))
        deg = np.asarray(w.sum(axis=1)).ravel()
        self._w = diags(1 / np.maximum(deg, 1)) @ w  # each row: the mean of a bush's neighbours
        self._has_nb = deg > 0
        self._index = {t: k for k, t in enumerate(self.tags)}
        self._unit = unit
        self._units = {u: np.flatnonzero(unit == u) for u in np.unique(unit)}

    # --- one day -------------------------------------------------------------------------------

    def daily(self, c: psycopg.Connection, day: date) -> int:
        if getattr(self, "_w", None) is None:
            self._setup(c)
        if self.day is not None and day <= self.day:
            return 0
        self._predict()
        n = self._observe(c, day)
        self.day = day
        self._write(c, day)
        return n

    def _predict(self) -> None:
        p = self.p
        nb_sick = self._w @ (p[:, 2] + p[:, 3])  # neighbours' chance of grade 2+
        up0 = UP_PER_DAY[0] * (1 + NEIGHBOUR_PRESSURE * nb_sick)
        new = p.copy()
        for k, up in ((0, up0), (1, UP_PER_DAY[1]), (2, UP_PER_DAY[2])):
            move = p[:, k] * up
            new[:, k] -= move
            new[:, k + 1] += move
        for k in (1, 2, 3):
            move = p[:, k] * DOWN_PER_DAY[k]
            new[:, k] -= move
            new[:, k - 1] += move
        # what the block's recent observations say (rust is patchy, but it runs in blocks)
        for u, idx in self._units.items():
            hist = self.unit_hist.get(u, [])
            if not hist:
                continue
            counts = np.sum([h for _, h in hist], axis=0)
            target = (counts + BLOCK_PRIOR_N * PRIOR) / (counts.sum() + BLOCK_PRIOR_N)
            new[idx] = (1 - BLOCK_PULL) * new[idx] + BLOCK_PULL * target
        mixed = self._w @ new
        new = np.where(self._has_nb[:, None], (1 - SPREAD) * new + SPREAD * mixed, new)
        self.p = new / new.sum(axis=1, keepdims=True)
        self.a = BORER_PRIOR[0] + (self.a - BORER_PRIOR[0]) * BORER_FORGET
        self.b = BORER_PRIOR[1] + (self.b - BORER_PRIOR[1]) * BORER_FORGET

    def _observe(self, c: psycopg.Connection, day: date) -> int:
        rows = c.execute(
            "SELECT tag, seen, rust_class, bored_of_30, source, confidence FROM plant_observations"
            " WHERE day = %s",
            (day,),
        ).fetchall()
        # the estate's own work: a dead bush dug out, a new one planted (a fresh start)
        for tag, event in c.execute(
            "SELECT tag, event FROM plant_events WHERE day = %s"
            " AND event IN ('uprooted', 'replanted')",
            (day,),
        ):
            k = self._index.get(tag)
            if k is None:
                continue
            if event == "uprooted":
                self.dead[k] = True
            else:
                self.dead[k] = False
                self.p[k] = PRIOR
                self.a[k], self.b[k] = BORER_PRIOR
        n = 0
        day_counts: dict = {}
        for tag, seen, cls, bored, source, conf in rows:
            k = self._index.get(tag)
            if k is None:
                continue
            n += 1
            prev = self.last_seen.get(tag)
            srcs = set(prev[1].split(",")) if prev and prev[0] == day else set()
            self.last_seen[tag] = (day, ",".join(sorted(srcs | {source or "person"})))
            if seen == "dead":
                self.dead[k] = True
                continue
            self.dead[k] = False
            if cls == 0 and source == "drone" and (conf or 0) < DRONE_CLEAN_CONF:
                cls = None  # (the drone saw no rust -- but through this much shade it couldn't)
            if cls is not None:
                q = float(conf) if conf is not None else SOURCE_CONF.get(source or "person", 0.6)
                day_counts.setdefault(self._unit[k], np.zeros(4))[int(cls)] += q
                like = _likelihood(int(cls), q)
                post = self.p[k] * like
                self.p[k] = post / post.sum()
            if bored is not None:
                self.a[k] += bored
                self.b[k] += 30 - bored
        cutoff = day - timedelta(days=BLOCK_WINDOW_DAYS)
        for u in set(self.unit_hist) | set(day_counts):
            hist = [(d, h) for d, h in self.unit_hist.get(u, []) if d > cutoff]
            if u in day_counts:
                hist.append((day, day_counts[u]))
            self.unit_hist[u] = hist
        return n

    # --- what it believes ------------------------------------------------------------------

    def estimates(self) -> dict:
        grade = self.p @ np.arange(4)
        mean = self.a / (self.a + self.b)
        sd = np.sqrt(self.a * self.b / ((self.a + self.b) ** 2 * (self.a + self.b + 1)))
        return {
            "rust_class": grade,
            "p_rust2": self.p[:, 2] + self.p[:, 3],
            "rust_sure": self.p.max(axis=1),
            "borer": mean,
            "borer_sd": sd,
        }

    def _write(self, c: psycopg.Connection, day: date) -> None:
        e = self.estimates()
        rows = []
        for k, tag in enumerate(self.tags):
            seen = self.last_seen.get(tag)
            rows.append(
                (
                    tag,
                    day,
                    float(e["rust_class"][k]),
                    float(e["p_rust2"][k]),
                    float(e["rust_sure"][k]),
                    float(e["borer"][k]),
                    float(e["borer_sd"][k]),
                    seen[0] if seen else None,
                    seen[1] if seen else None,
                )
            )
        with c.cursor() as cur:
            cur.execute("CREATE TEMP TABLE IF NOT EXISTS tp (LIKE twin_plants) ON COMMIT DROP")
            with cur.copy("COPY tp FROM STDIN") as cp:
                for r in rows:
                    cp.write_row(r)
            cur.execute(
                "INSERT INTO twin_plants SELECT * FROM tp ON CONFLICT (tag) DO UPDATE SET"
                " updated_on = EXCLUDED.updated_on, rust_class = EXCLUDED.rust_class,"
                " p_rust2 = EXCLUDED.p_rust2, rust_sure = EXCLUDED.rust_sure,"
                " borer = EXCLUDED.borer, borer_sd = EXCLUDED.borer_sd,"
                " last_seen = EXCLUDED.last_seen, seen_by = EXCLUDED.seen_by"
            )
            cur.execute("DROP TABLE IF EXISTS tp")


OFF_BY = {1: 0.7, 2: 0.25, 3: 0.05}  # how an observer's misses spread: mostly one grade off


def _likelihood(seen: int, q: float) -> np.ndarray:
    """P(reported `seen` | true grade g), g = 0..3: right with confidence q; otherwise wrong
    by one grade far more often than by three."""
    off = np.array([OFF_BY.get(abs(seen - g), 0.0) for g in range(4)])
    off[seen] = 0.0
    like = (1 - q) * off / off.sum()
    like[seen] = q
    return like


def replay_from(day: date) -> date:
    return day - timedelta(days=28)
