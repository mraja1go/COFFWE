"""Individual plants: every coffee bush, pepper vine, areca palm and shade tree.

How this relates to the block model
  The calibrated block model (coffee.py, pests.py) stays the authority on *how much*
  happens in each block x variety: how much leaf area carries rust, what share of
  berries the borer has bored, how many kilos of cherry hang on the bushes. This layer
  decides *which plants* carry it -- so the block's numbers are always the mean (or sum)
  of its plants, and Phase 2's calibration and reports stay valid.

  Each day, for each block x variety:
  * if the block's rust (or borer) went UP, the new infection is shared out among the
    plants in proportion to how exposed each one is: spores from infected neighbours
    (a distance kernel -- rust splashes a few metres, borer females fly further),
    a little background, the plant's own susceptibility (weak, very young and old
    bushes catch more), and how much healthy leaf (or host berry) it still has;
  * if it went DOWN (leaves fall, new flush, Bordeaux, picking), every plant's load
    shrinks by the same factor, so the spatial pattern -- the hot spots -- persists.
  The result: rust and borer appear in patches that grow outward from where they
  started, exactly as scouts see them in the field, while the block totals match.

What each plant has of its own
  Traits drawn once (seeded): vigour, age, and so a yield factor (no crop before ~3
  years, full at ~6, declining after ~35). Daily: rust lesions and leaf fall, bored
  berries, cherries on the bush (the block's crop shared by yield factor x leaf
  health), a health score and a status. Plants also die -- a small background hazard,
  raised by heavy defoliation, water stress and age -- and the manager replants dead
  ones in the next monsoon planting window (mid-June to July); a replant is a young
  bush with no crop for three years.

  Pepper vines can catch quick wilt (Phytophthora foot rot): a soil-borne disease of
  waterlogged monsoon soils that spreads to neighbouring vines and usually kills.
  Areca palms get koleroga (fruit rot) in heavy monsoon rain, which clears up after.
  Shade trees occasionally fall in monsoon storms.

Scouting (what the estate can *know*)
  Every week the field workers scout two rows per block (rotating), grading rust on
  each bush 0-3 and counting bored berries in a 30-berry sample on every fifth bush,
  and they check a sample of pepper vines and areca palms. Scouts make human errors:
  light rust is often missed, grades are sometimes one off, and the odd healthy bush
  is marked rusty. Pickers also report dead bushes in the blocks they pick.
"""

import math
from datetime import date, timedelta

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from coffwe.estate_data import BLOCKS, worker_specs

COFFEE = ("AR", "RB")
STATUS = [
    "healthy",
    "young",
    "water stress",
    "rust",
    "severe rust",
    "borer",
    "quick wilt",
    "fruit rot",
    "dead",
    "stem borer",
    "gap",  # uprooted, waiting to be replanted (M8+)
]
STATUS_CODE = {s: i for i, s in enumerate(STATUS)}

# spread kernels: (radius m, length scale m)
RUST_KERNEL = (7.0, 2.5)
BORER_KERNEL = (12.0, 4.0)
WILT_KERNEL = (5.0, 2.0)
KOLEROGA_KERNEL = (10.0, 4.0)
STRESS_STATUS = 0.65  # 1 - Ks: severe soil-water stress (bushes wilting by midday)
BORER_STATUS = 0.08  # bored share that marks a bush (near the usual 5-10% action level)
RUST_BACKGROUND = 0.15  # share of new rust landing "anywhere in the block" (wind-blown)
BORER_BACKGROUND = 0.1

# mortality (per year, before multipliers)
COFFEE_DEATH_PER_YEAR = 0.004
TREE_FALL_PER_YEAR = 0.002
STORM_WIND_MS = 11.0  # days with gusts like this multiply tree falls
PLANTING_WINDOW = ((6, 15), (7, 31))  # the rains: seedlings planted then need no watering
UPROOT_DAYS = (3, 15)  # a dead plant is uprooted by the field gang within ~2 weeks
REPLANT_WINDOW_SHARE = 0.2  # of the waiting gaps replanted each day of the planting window
REPLANT_WATERED_SHARE = 0.1  # ...each day outside it, where dry-season irrigation is on
REPLANT_WATERED_AFTER = 7  # days after uprooting (the pit is dug, the seedling ordered)
SAPLING = {"AR": "SAP-AR", "RB": "SAP-RB", "PP": "CUT-PP", "AN": "SAP-AN"}  # trees: SAP-NATIVE

# pepper quick wilt (Phytophthora capsici)
WILT_BASE_PER_DAY = 3e-4  # on fully waterlogged soil after heavy rain
WILT_SPREAD = 25.0  # multiplier per unit of infected-neighbour kernel weight
WILT_SYMPTOM_DAYS = 7
WILT_DEATH_DAYS = (18, 45)
WILT_RECOVERY = 0.15  # share of infected vines that survive (good drainage, Trichoderma)

# areca koleroga (Phytophthora meadii)
KOLEROGA_GROWTH = 0.035
KOLEROGA_DECAY = 1 / 35

# white stem borer (Xylotrechus quadripes): larvae tunnel in Arabica stems; the bush
# yellows, wilts and dies within the year. Adults emerge and lay eggs on sunny bushes
# nearby in two flight seasons. Absent unless introduced (Nature panel).
WSB_DAYS_TO_DEATH = 240
WSB_VISIBLE = 0.25  # progression at which yellowing / bore holes show
WSB_FLIGHT_MONTHS = {4, 5, 10, 11, 12}
WSB_SPREAD = 0.02  # per day, per unit of kernel weight of emerging neighbours
WSB_ROBUSTA = 0.15  # Robusta is much less attacked
WSB_TRACING_MONTHS = {4, 5, 10, 11}  # the gang traces every bush in the flight seasons...
WSB_TRACING_FINDS = 0.7  # ...and spots most of the visibly infested ones

# scouting errors
RUST_CLASS_EDGES = (0.02, 0.10, 0.30)  # true lesion share -> class 0/1/2/3
SCOUT_MISS = {1: 0.35, 2: 0.10, 3: 0.02}
SCOUT_OFF_BY_ONE = 0.15
SCOUT_FALSE_ALARM = 0.02
SCOUT_ROWS_PER_WEEK = 2
SCOUT_BERRY_SAMPLE = 30
SCOUT_DAY = 0  # Monday
SNAPSHOT_DAY = 6  # Sunday: weekly snapshot of every plant


def _kernel(x: np.ndarray, y: np.ndarray, radius: float, scale: float) -> csr_matrix:
    """Sparse neighbour weights w_ij = exp(-d/scale) for d < radius, i != j."""
    pts = np.column_stack([x, y])
    pairs = cKDTree(pts).query_pairs(radius, output_type="ndarray")
    if len(pairs) == 0:
        return csr_matrix((len(x), len(x)))
    d = np.hypot(*(pts[pairs[:, 0]] - pts[pairs[:, 1]]).T)
    w = np.exp(-d / scale)
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    return csr_matrix((np.concatenate([w, w]), (rows, cols)), shape=(len(x), len(x)))


def _share_out(add_total: float, weight: np.ndarray, room: np.ndarray) -> np.ndarray:
    """Distribute `add_total` in proportion to `weight`, never past each plant's `room`."""
    out = np.zeros_like(weight)
    left = add_total
    w = weight.copy()
    for _ in range(6):
        if left <= 1e-12 or w.sum() <= 0:
            break
        give = left * w / w.sum()
        give = np.minimum(give, room - out)
        out += give
        left = add_total - out.sum()
        w = np.where(room - out > 1e-9, w, 0.0)
    return out


def yield_factor(age: np.ndarray) -> np.ndarray:
    """Crop relative to a mature bush: none before 3 years, full by 6, declining after 35."""
    ramp = np.clip((age - 3.0) / 3.0, 0, 1)
    decline = np.clip(1 - (age - 35.0) / 30.0, 0.3, 1)
    return ramp * decline


class PlantLayer:
    def __init__(self, rng: np.random.Generator, start: date) -> None:
        from coffwe.twin.placement import place_block  # where every plant stands

        self.rng = rng
        ents = [e for b in BLOCKS for e in place_block(b.code) if e.kind == "plant"]
        self.n = n = len(ents)
        self.tag = np.array([e.code for e in ents])
        self.block = np.array([e.area for e in ents])
        self.species = np.array([e.attrs["species"] for e in ents])
        self.x = np.array([e.x for e in ents])
        self.y = np.array([e.y for e in ents])
        self.is_coffee = np.isin(self.species, COFFEE)
        self.is_pepper = self.species == "PP"
        self.is_areca = self.species == "AN"
        self.is_tree = ~(self.is_coffee | self.is_pepper | self.is_areca)
        self.unit = np.where(
            self.is_coffee, np.char.add(np.char.add(self.block, "-"), self.species), ""
        )

        # traits
        self.vigour = np.clip(rng.lognormal(0.0, 0.18, n), 0.5, 1.8)
        age = np.where(rng.random(n) < 0.85, rng.uniform(8, 35, n), rng.uniform(1, 8, n))
        age = np.where(self.is_pepper, rng.uniform(3, 20, n), age)
        age = np.where(self.is_areca, rng.uniform(5, 30, n), age)
        self.age = np.where(self.is_tree, rng.uniform(15, 80, n), age)
        self.wilt_death_day = rng.integers(*WILT_DEATH_DAYS, n)

        # state
        self.alive = np.ones(n, dtype=bool)
        self.died_on: dict[int, date] = {}
        self.rust = np.zeros(n)
        self.defol = np.zeros(n)
        self.borer = np.zeros(n)
        self.cherry_kg = np.zeros(n)
        self.ripe_share = np.zeros(n)
        self.wilt_days = np.zeros(n, dtype=int)  # 0 = not infected
        self.koleroga = np.zeros(n)
        self.water_stress = np.zeros(n)

        # neighbourhoods (within a block x variety for coffee; within a block otherwise)
        self.units: dict[str, np.ndarray] = {}
        self.k_rust: dict[str, csr_matrix] = {}
        self.k_borer: dict[str, csr_matrix] = {}
        for u in np.unique(self.unit[self.is_coffee]):
            idx = np.flatnonzero(self.unit == u)
            self.units[u] = idx
            self.k_rust[u] = _kernel(self.x[idx], self.y[idx], *RUST_KERNEL)
            self.k_borer[u] = _kernel(self.x[idx], self.y[idx], *BORER_KERNEL)
        self.pepper_idx = np.flatnonzero(self.is_pepper)
        self.k_wilt = _kernel(self.x[self.pepper_idx], self.y[self.pepper_idx], *WILT_KERNEL)
        self.areca_idx = np.flatnonzero(self.is_areca)
        self.k_kol = _kernel(self.x[self.areca_idx], self.y[self.areca_idx], *KOLEROGA_KERNEL)
        self.block_index = {b.code: i for i, b in enumerate(BLOCKS)}
        self.block_of = np.array([self.block_index[b] for b in self.block])
        self.shade_pct = np.array([b.shade_pct for b in BLOCKS], dtype=float)

        # scouting: which coffee row each bush is in, per block (rows rotate week by week)
        row = np.array([e.attrs.get("row", 0) for e in ents])
        self.row = row
        self.scout_week = 0
        self.field_workers = [w.code for w in worker_specs() if w.role == "field_worker"]

        self.weekly: list[dict] = []  # snapshot rows (column-wise per week, see snapshot())
        self.events: list[dict] = []
        self.scouting: list[dict] = []
        self.reported_dead: dict[int, date] = {}
        self.start = start

    # --- the daily step ----------------------------------------------------------

    def on_day(
        self,
        day: date,
        pest_units: dict,  # unit code -> PestUnit (rust_incidence, defoliated, infestation)
        coffee_rows: list[dict],  # today's coffee.on_day rows
        water_stress: np.ndarray,  # per block
        soil_moisture: np.ndarray,  # per block (mean over the day)
        rain_mm: float,
        rain_3d_mm: float,
        max_wind_ms: float,
        picked_blocks: set[str],
    ) -> None:
        self.age += 1 / 365.25
        self.water_stress = water_stress[self.block_of]
        crop = {f"{r['block_code']}-{r['variety']}": r for r in coffee_rows}
        # deaths and replanting first, so today's crop and pests are shared among the living
        self._mortality(day, max_wind_ms)
        self._replant(day)

        for u, idx in self.units.items():
            live = idx[self.alive[idx]]
            if len(live) == 0:
                continue
            p = pest_units[u]
            # susceptibility: weak bushes, very young and very old ones catch more
            susc = (1.15 - 0.3 * np.clip(self.vigour[live] - 1, -0.5, 0.5)) * np.where(
                (self.age[live] < 4) | (self.age[live] > 40), 1.3, 1.0
            )
            self._track(
                live,
                idx,
                self.rust,
                p.rust_incidence,
                self.k_rust[u],
                susc,
                RUST_BACKGROUND,
                cap=0.95,
            )
            self._track(
                live, idx, self.defol, p.defoliated, None, self.rust[live] + 0.02, 0.0, cap=0.9
            )
            # cherries: the block's crop shared by yield factor x leaf health
            r = crop.get(u)
            total = (r["green_kg"] + r["ripe_kg"] + r["overripe_kg"]) if r else 0.0
            share = yield_factor(self.age[live]) * self.vigour[live]
            share = share * (1 - 0.8 * self.defol[live] - 0.3 * self.rust[live])
            share = np.clip(share, 0, None)
            self.cherry_kg[idx] = 0.0
            if share.sum() > 0:
                self.cherry_kg[live] = total * share / share.sum()
            self.ripe_share[idx] = (
                (r["ripe_kg"] + r["overripe_kg"]) / total if r and total > 0 else 0
            )
            picked = getattr(self, "picked_on", None)
            if picked and total > 0:  # live estate: a picked bush ripens again over ~12 days
                ripe_total = r["ripe_kg"] + r["overripe_kg"]
                w = np.array(
                    [min(1.0, (day - picked[j]).days / 12) if j in picked else 1.0 for j in live]
                )
                ripe = self.cherry_kg[live] * w
                if ripe.sum() > 0:
                    self.ripe_share[live] = np.minimum(
                        ripe_total * ripe / ripe.sum() / np.maximum(self.cherry_kg[live], 1e-9), 1.0
                    )
            host = self.cherry_kg[live] / max(self.cherry_kg[live].mean(), 1e-9)
            self._track(
                live,
                idx,
                self.borer,
                p.infestation if total > 0 else 0.0,
                self.k_borer[u],
                host + 0.05,
                BORER_BACKGROUND,
                cap=0.98,
            )

        self._pepper(day, soil_moisture, rain_3d_mm)
        self._areca(day, rain_mm)
        self._stem_borer(day, self._shade())
        if day.weekday() == SCOUT_DAY and day >= self.start:
            if getattr(self, "human_scouts", True):  # (scouting by machines only: no walk)
                self._scout(day)
            self._trace_stem_borer(day)
        self._pickers_report(day, picked_blocks)
        if day.weekday() == SNAPSHOT_DAY:
            self.snapshot(day)

    def _track(self, live, idx, arr, target, kernel, weight, background, cap):
        """Move the mean of arr over `live` plants to `target` (see module docstring)."""
        current = arr[live].mean()
        if target > current + 1e-9:
            add = (target - current) * len(live)
            if kernel is not None:
                # local spores: infected neighbours' load, kernel-weighted
                local = kernel @ arr[idx]
                local = local[np.searchsorted(idx, live)]
                local = local / max(local.mean(), 1e-9) if local.sum() > 0 else np.ones(len(live))
                exposure = background + (1 - background) * local
            else:
                exposure = np.ones(len(live))
            w = np.clip(weight, 0, None) * exposure * (cap - arr[live])
            arr[live] += _share_out(add, np.clip(w, 0, None), cap - arr[live])
        elif current > 1e-12:
            arr[live] *= max(target, 0.0) / current

    def _pepper(self, day: date, soil_moisture: np.ndarray, rain_3d_mm: float) -> None:
        i = self.pepper_idx
        live = self.alive[i]
        infected = self.wilt_days[i] > 0
        self.wilt_days[i] = np.where(infected & live, self.wilt_days[i] + 1, self.wilt_days[i])
        monsoon = 6 <= day.month <= 10
        wet = np.clip((soil_moisture[self.block_of[i]] - 0.22) / 0.1, 0, 1) * min(
            rain_3d_mm / 40, 1.5
        )
        if monsoon:
            pressure = self.k_wilt @ (infected & live).astype(float)
            p = WILT_BASE_PER_DAY * wet * (1 + WILT_SPREAD * pressure)
            new = live & ~infected & (self.rng.random(len(i)) < p)
            self.wilt_days[i[new]] = 1
        # outcomes: most infected vines die; a few recover
        done = live & (self.wilt_days[i] >= self.wilt_death_day[i])
        for k in np.flatnonzero(done):
            j = i[k]
            if self.rng.random() < WILT_RECOVERY:
                self.wilt_days[j] = 0
            else:
                self._die(j, day, "quick wilt")

    def _areca(self, day: date, rain_mm: float) -> None:
        i = self.areca_idx
        live = self.alive[i]
        if 6 <= day.month <= 9 and rain_mm > 15:
            neighbours = self.k_kol @ self.koleroga[i]
            norm = neighbours / max(neighbours.mean(), 1e-9) if neighbours.sum() > 0 else 1.0
            grow = KOLEROGA_GROWTH * min(rain_mm / 40, 2) * (0.3 + 0.7 * norm)
            grow *= self.rng.lognormal(0, 0.5, len(i))
            self.koleroga[i] = np.where(
                live, np.clip(self.koleroga[i] + grow * (1 - self.koleroga[i]), 0, 1), 0
            )
        else:
            self.koleroga[i] *= 1 - KOLEROGA_DECAY

    def _mortality(self, day: date, max_wind_ms: float) -> None:
        rng = self.rng
        c = self.is_coffee & self.alive
        hazard = (
            COFFEE_DEATH_PER_YEAR
            / 365.25
            * (1 + 8 * self.defol**2)
            * (1 + 2 * self.water_stress**3)
        )
        hazard *= np.where(self.age > 40, 2.0, 1.0) * np.where(self.age < 1, 3.0, 1.0)
        for j in np.flatnonzero(c & (rng.random(self.n) < hazard)):
            cause = (
                "defoliation"
                if self.defol[j] > 0.4
                else "drought"
                if self.water_stress[j] > STRESS_STATUS
                else "age/weakness"
            )
            self._die(j, day, cause)
        storm = 25.0 if max_wind_ms > STORM_WIND_MS else 1.0
        t = self.is_tree & self.alive
        for j in np.flatnonzero(t & (rng.random(self.n) < TREE_FALL_PER_YEAR / 365.25 * storm)):
            self._die(j, day, "storm fall" if storm > 1 else "age")

    def _life(self):
        """The plants' life-cycle bookkeeping (uprooting, replanting): its own random stream,
        and state that older checkpoints don't have."""
        if getattr(self, "uproot_on", None) is None:
            from coffwe.sim.rng import stream

            self.life_rng = stream(getattr(self, "seed", 42), "plant-lifecycle")
            self.uproot_on: dict[int, date] = {}  # dead plant -> the day it's uprooted
            self.uprooted: dict[int, date] = {}  # gap -> the day it was uprooted
            self.death_cause: dict[int, str] = {}
            self.generation = np.zeros(self.n, dtype=np.int16)  # 0 = the original planting
            self.planted_today: list[str] = []
        return self.life_rng

    def _die(self, j: int, day: date, cause: str) -> None:
        r = self._life()
        self.death_cause[j] = cause
        if cause.startswith("uprooted"):  # (the stem-borer gang: uprooted as it's found)
            self.uproot_on[j] = day
        else:
            self.uproot_on[j] = day + timedelta(days=int(r.integers(*UPROOT_DAYS)))
        self.alive[j] = False
        self.died_on[j] = day
        self.rust[j] = self.defol[j] = self.borer[j] = self.cherry_kg[j] = self.koleroga[j] = 0.0
        self.wilt_days[j] = 0
        if getattr(self, "wsb", None) is not None:
            self.wsb[j] = 0.0
        self.events.append({"day": day, "tag": str(self.tag[j]), "event": "died", "cause": cause})

    def _replant(self, day: date) -> None:
        """Every dead plant is uprooted within ~2 weeks (it's a source of disease) and the gap
        replanted with the rains -- or within a month where the dry-season irrigation runs."""
        r = self._life()
        self.planted_today = []
        for j in [j for j in self.died_on if j not in self.uproot_on and j not in self.uprooted]:
            self.uproot_on[j] = day  # (dead before this bookkeeping existed: due now)
        for j, due in list(self.uproot_on.items()):
            if day >= due:
                self.uproot(j, day)
        (m0, d0), (m1, d1) = PLANTING_WINDOW
        rains = (m0, d0) <= (day.month, day.day) <= (m1, d1)
        watered = bool((getattr(self, "pol", None) or {}).get("dry_irrigation", False))
        for j, when in list(self.uprooted.items()):
            if rains and r.random() < REPLANT_WINDOW_SHARE:
                self.replant(j, day, "gap filling, with the rains")
            elif (
                watered
                and (day - when).days >= REPLANT_WATERED_AFTER
                and r.random() < REPLANT_WATERED_SHARE
            ):
                self.replant(j, day, "gap filling, hand-watered")

    def uproot(self, j: int, day: date) -> None:
        """The field gang digs out the dead plant: the place becomes a gap."""
        self._life()
        self.uproot_on.pop(j, None)
        if j in self.uprooted or self.alive[j]:
            return
        self.uprooted[j] = day
        cause = self.death_cause.get(j, "")
        self.events.append(
            {
                "day": day,
                "tag": str(self.tag[j]),
                "event": "uprooted",
                "cause": f"dead ({cause})" if cause else "dead",
            }
        )

    def replant(self, j: int, day: date, cause: str) -> None:
        """A nursery-raised seedling goes into the gap where plant j died (same tag)."""
        self._life()
        if not self.alive[j] and j not in self.uprooted:
            self.uproot(j, day)  # (an order to replant at once: dig the dead one out first)
        self.uprooted.pop(j, None)
        self.death_cause.pop(j, None)
        self.generation[j] += 1
        self.planted_today.append(str(self.species[j]))
        self.alive[j] = True
        self.died_on.pop(j, None)
        self.age[j] = 0.75 if not self.is_tree[j] else 1.5
        self.vigour[j] = float(np.clip(self.rng.lognormal(0.05, 0.15), 0.6, 1.6))
        self.wilt_death_day[j] = int(self.rng.integers(*WILT_DEATH_DAYS))
        self.events.append(
            {
                "day": day,
                "tag": str(self.tag[j]),
                "event": "replanted",
                "cause": f"{cause} (planting no. {int(self.generation[j]) + 1})",
            }
        )

    # --- introduced outbreaks (the Nature panel) ------------------------------------

    def _shade(self) -> np.ndarray:
        if getattr(self, "shade_pct", None) is None:  # older checkpoints
            self.shade_pct = np.array([b.shade_pct for b in BLOCKS], dtype=float)
        return self.shade_pct

    def _wsb(self) -> np.ndarray:
        if getattr(self, "wsb", None) is None:  # checkpoints from before stem borer existed
            self.wsb = np.zeros(self.n)
        return self.wsb

    def near(self, idx: np.ndarray, x: float, y: float, radius: float) -> np.ndarray:
        """Weights 1 at the spot, fading to ~0.1 at `radius`; 0 beyond (for plants idx)."""
        d = np.hypot(self.x[idx] - x, self.y[idx] - y)
        return np.where(d <= radius, np.exp(-2.3 * d / radius), 0.0)

    def introduce(
        self, kind: str, idx: np.ndarray, x: float, y: float, radius: float, severity: float
    ) -> dict:
        """Seed an outbreak around (x, y) among plants idx. Returns what was done; for rust
        and borer also the rise in the plants' mean load (the block model adds the same)."""
        live = idx[self.alive[idx]]
        w = self.near(live, x, y, radius)
        hit, wh = live[w > 0], w[w > 0]
        if kind in ("rust", "borer"):
            arr, cap = (self.rust, 0.95) if kind == "rust" else (self.borer, 0.98)
            before = arr[live].sum()
            arr[hit] = np.minimum(cap, arr[hit] + severity * wh)
            rise = float((arr[live].sum() - before) / len(live))
            return {"plants": int(len(hit)), "mean_rise": rise}
        if kind in ("stem_borer", "quick_wilt"):
            state = self._wsb() if kind == "stem_borer" else self.wilt_days
            take = self.rng.random(len(hit)) < severity * wh
            take[np.argmax(wh)] = True  # the bush at the spot is where it starts
            fresh = hit[take & (state[hit] == 0)]
            state[fresh] = 0.01 if kind == "stem_borer" else 1
            return {"plants": int(len(fresh))}
        if kind == "koleroga":
            self.koleroga[hit] = np.maximum(self.koleroga[hit], np.minimum(1.0, severity * wh))
            return {"plants": int(len(hit))}
        raise ValueError(f"unknown plant outbreak {kind!r}")

    def _stem_borer(self, day: date, shade_of_block: np.ndarray) -> None:
        wsb = getattr(self, "wsb", None)
        if wsb is None or not (wsb > 0).any():
            return  # (no random draws at all unless the pest is on the estate)
        wsb[self.alive & (wsb > 0)] += 1 / WSB_DAYS_TO_DEATH
        for j in np.flatnonzero(self.alive & (wsb >= 1)):
            self._die(j, day, "white stem borer")
        if day.month not in WSB_FLIGHT_MONTHS:
            return
        for u, idx in self.units.items():
            emerging = ((wsb[idx] > WSB_VISIBLE) & self.alive[idx]).astype(float)
            if not emerging.any():
                continue
            pressure = self.k_borer[u] @ emerging
            sun = 1.3 - shade_of_block[self.block_of[idx]] / 100  # sunny bushes attract them
            p = WSB_SPREAD * pressure * sun * (WSB_ROBUSTA if u.endswith("-RB") else 1.0)
            fresh = idx[self.alive[idx] & (wsb[idx] == 0) & (self.rng.random(len(idx)) < p)]
            wsb[fresh] = 0.01

    # --- health and status -------------------------------------------------------

    def health(self) -> np.ndarray:
        base = np.clip(0.85 + 0.6 * (self.vigour - 1), 0.5, 1.0)
        h = base * (1 - 0.8 * self.defol - 0.35 * self.rust) * (1 - 0.25 * self.borer)
        h = h * (1 - 0.25 * np.where(self.is_coffee, self.water_stress, 0))
        wilt = np.where(
            self.wilt_days > WILT_SYMPTOM_DAYS, 1 - self.wilt_days / self.wilt_death_day, 1
        )
        h = h * np.where(self.is_pepper, np.clip(wilt, 0.05, 1), 1) * (1 - 0.5 * self.koleroga)
        h = np.where(self.age < 1, h * 0.8, h)
        wsb = getattr(self, "wsb", None)
        if wsb is not None:
            h = h * (1 - 0.8 * np.clip(wsb, 0, 1))
        nutrition = getattr(self, "block_nutrition", None)
        if nutrition is not None:  # a hungry soil: paler, weaker bushes
            h = h * (0.75 + 0.25 * nutrition[self.block_of])
        return np.where(self.alive, np.clip(h, 0, 1), 0.0)

    def status(self) -> np.ndarray:
        s = np.full(self.n, STATUS_CODE["healthy"])
        s = np.where(
            self.is_coffee & (self.water_stress > STRESS_STATUS), STATUS_CODE["water stress"], s
        )
        s = np.where(self.borer > BORER_STATUS, STATUS_CODE["borer"], s)
        s = np.where(self.rust > 0.08, STATUS_CODE["rust"], s)
        s = np.where((self.rust > 0.3) | (self.defol > 0.4), STATUS_CODE["severe rust"], s)
        s = np.where(self.koleroga > 0.15, STATUS_CODE["fruit rot"], s)
        s = np.where(self.wilt_days > WILT_SYMPTOM_DAYS, STATUS_CODE["quick wilt"], s)
        s = np.where((self.age < 3) & ~self.is_tree, STATUS_CODE["young"], s)
        wsb = getattr(self, "wsb", None)
        if wsb is not None:
            s = np.where(wsb > WSB_VISIBLE, STATUS_CODE["stem borer"], s)
        s = np.where(self.alive, s, STATUS_CODE["dead"])
        gaps = list(getattr(self, "uprooted", None) or ())
        if gaps:
            s[gaps] = STATUS_CODE["gap"]
        return s

    def snapshot(self, day: date) -> None:
        self.weekly.append(
            {
                "day": day,
                "health": self.health().astype(np.float32),
                "status": self.status().astype(np.int8),
                "rust": self.rust.astype(np.float32),
                "defoliation": self.defol.astype(np.float32),
                "borer": self.borer.astype(np.float32),
                "cherry_kg": self.cherry_kg.astype(np.float32),
                "age": self.age.astype(np.float32),
            }
        )

    def weekly_frame(self):
        import pandas as pd

        frames = []
        for snap in self.weekly:
            f = pd.DataFrame({k: v for k, v in snap.items() if k != "day"})
            f.insert(0, "tag", self.tag)
            f.insert(0, "day", pd.Timestamp(snap["day"]))
            frames.append(f)
        out = pd.concat(frames, ignore_index=True)
        out["status"] = pd.Categorical.from_codes(out["status"], STATUS)
        return out.set_index("day")

    # --- what the estate can know --------------------------------------------------

    def _rust_class(self, r: np.ndarray) -> np.ndarray:
        return np.searchsorted(RUST_CLASS_EDGES, r, side="right")

    def _scout(self, day: date) -> None:
        rng = self.rng
        self.scout_week += 1
        for bi in self.block_index.values():
            in_block = self.is_coffee & (self.block_of == bi)
            rows = np.unique(self.row[in_block])
            if len(rows) == 0:
                continue
            start = (self.scout_week * SCOUT_ROWS_PER_WEEK) % len(rows)
            chosen = rows[[(start + k) % len(rows) for k in range(SCOUT_ROWS_PER_WEEK)]]
            observer = self.field_workers[bi % len(self.field_workers)]
            for n, j in enumerate(np.flatnonzero(in_block & np.isin(self.row, chosen))):
                rec = {
                    "day": day,
                    "tag": str(self.tag[j]),
                    "observer": observer,
                    "seen": "dead" if not self.alive[j] else "alive",
                    "rust_class": None,
                    "bored_of_30": None,
                }
                if self.alive[j]:
                    true = int(self._rust_class(np.array([self.rust[j]]))[0])
                    seen = true
                    if true > 0 and rng.random() < SCOUT_MISS[true]:
                        seen = 0
                    elif true == 0 and rng.random() < SCOUT_FALSE_ALARM:
                        seen = 1
                    elif seen > 0 and rng.random() < SCOUT_OFF_BY_ONE:
                        seen = int(np.clip(seen + rng.choice([-1, 1]), 1, 3))
                    rec["rust_class"] = seen
                    wsb = getattr(self, "wsb", None)
                    if wsb is not None and wsb[j] > WSB_VISIBLE and rng.random() < 0.8:
                        rec["seen"] = "stem borer"  # yellowing, bore holes, sawdust
                    if n % 5 == 0 and self.cherry_kg[j] > 0.01:
                        rec["bored_of_30"] = int(rng.binomial(SCOUT_BERRY_SAMPLE, self.borer[j]))
                self.scouting.append(rec)
            # pepper vines and areca palms: a 5% sample per block each week
            for mask, kind in ((self.is_pepper, "pepper"), (self.is_areca, "areca")):
                cand = np.flatnonzero(mask & (self.block_of == bi))
                if len(cand) == 0:
                    continue
                for j in rng.choice(cand, max(1, len(cand) // 20), replace=False):
                    if not self.alive[j]:
                        seen = "dead"
                    elif kind == "pepper":
                        sym = self.wilt_days[j] > WILT_SYMPTOM_DAYS and rng.random() < 0.9
                        seen = "quick wilt" if sym else "alive"
                    else:
                        seen = (
                            "fruit rot"
                            if self.koleroga[j] > 0.15 and rng.random() < 0.85
                            else "alive"
                        )
                    self.scouting.append(
                        {
                            "day": day,
                            "tag": str(self.tag[j]),
                            "observer": observer,
                            "seen": seen,
                            "rust_class": None,
                            "bored_of_30": None,
                        }
                    )

    def _trace_stem_borer(self, day: date) -> None:
        """Stem-borer tracing: in the flight seasons, every Monday the gang checks every
        coffee bush for bore holes and yellowing (records only the ones it finds)."""
        wsb = getattr(self, "wsb", None)
        if wsb is None or day.month not in WSB_TRACING_MONTHS:
            return
        visible = np.flatnonzero(self.alive & (wsb > WSB_VISIBLE))
        if len(visible) == 0:
            return
        found = visible[self.rng.random(len(visible)) < WSB_TRACING_FINDS]
        for j in found:
            self.scouting.append(
                {
                    "day": day,
                    "tag": str(self.tag[j]),
                    "observer": "tracing gang",
                    "seen": "stem borer",
                    "rust_class": None,
                    "bored_of_30": None,
                }
            )

    def _pickers_report(self, day: date, picked_blocks: set[str]) -> None:
        """Pickers walk every row of the blocks they pick and report dead bushes."""
        for b in sorted(picked_blocks):  # sets iterate in a per-process order
            dead = np.flatnonzero(self.is_coffee & ~self.alive & (self.block == b))
            for j in dead:
                if self.reported_dead.get(j) == self.died_on.get(j):
                    continue  # already reported since it died
                self.reported_dead[j] = self.died_on.get(j)
                self.scouting.append(
                    {
                        "day": day,
                        "tag": str(self.tag[j]),
                        "observer": "pickers",
                        "seen": "dead",
                        "rust_class": None,
                        "bored_of_30": None,
                    }
                )


def rust_class_label(c: int | None) -> str:
    return {None: "not graded", 0: "none seen", 1: "light", 2: "moderate", 3: "severe"}[c]


def week_of(day: date) -> int:
    return math.floor(day.toordinal() / 7)
