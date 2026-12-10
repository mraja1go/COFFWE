"""Where every entity of the virtual estate stands.

Placement follows how estates are actually planted:
* coffee in rows along the contours (here east-west), spaced to the block's real
  density; where two varieties share a block, Arabica takes the higher ground;
* areca palms in their own rows between the coffee (B3's polyculture) or along the
  block border (B5); shade trees scattered through the block; the B10 buffer is forest;
* every pepper vine climbs a particular support -- an areca palm or a shade tree;
* tags are numbered row by row, the way a tagging crew walks, so the placement
  reproduces the database's own tags exactly (B3-RB-00001 ...).

The core gets real buildings with footprints and heights; machines stand in their
buildings; cattle in the shed and paddock; hives along the corridor fence; sensor
stations at their sites; workers at their workplace or, in the picking season, in
the blocks. Everything is deterministic: same code, same estate.
"""

import math
import zlib
from dataclasses import dataclass, field

import numpy as np

from coffwe.estate_data import (
    ASSETS,
    BLOCKS,
    CATTLE,
    SPECIES,
    STATIONS,
    block_species_counts,
    hive_specs,
    in_picking_season,
    worker_specs,
)
from coffwe.twin import world as W

# Blocks simulated and drawn plant by plant: all ten (the pilot was B3, B5, B10).
PILOT_BLOCKS = tuple(b.code for b in BLOCKS)
SEED = 7
COFFEE = ("AR", "RB")
SPECIES_NAME = {s.code: s.common_name for s in SPECIES}
SPECIES_CATEGORY = {s.code: s.category for s in SPECIES}

# Core buildings: (site code, footprint w x d m, height m, label)
BUILDINGS = [
    ("PROC", 34, 16, 8.0, "Wet processing shed"),
    ("DRY", 44, 22, 1.0, "Drying yard"),
    ("STORE", 28, 16, 7.0, "Storage warehouse"),
    ("LAB", 18, 12, 4.5, "Estate Lab"),
    ("COMPOST", 26, 14, 1.2, "Compost pits & biogas"),
    ("NURSERY", 30, 20, 3.0, "Nursery (shade net)"),
    ("COWSHED", 26, 12, 4.5, "Cow shed"),
    ("COOP", 12, 8, 2.5, "Chicken coop"),
    ("HOUSING", 36, 14, 5.0, "Worker housing"),
    ("WORKSHOP", 22, 14, 5.5, "Workshop & garage"),
]


@dataclass
class Entity:
    key: str  # unique: "plant:B3-RB-00147", "animal:C04", "building:LAB" ...
    kind: str  # plant | building | asset | animal | flock | hive | station | worker
    code: str
    name: str
    area: str  # block code, "CORE", "CORRIDOR", "WATER"
    group: str  # navigator group, e.g. "Coffee row 12", "Shade trees", "Machines"
    x: float
    y: float
    z: float
    attrs: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "code": self.code,
            "name": self.name,
            "area": self.area,
            "group_label": self.group,
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "z": round(self.z, 2),
            "attrs": self.attrs,
        }


def _poly_for(block_code: str) -> list[np.ndarray]:
    s = W.shapes()
    return [s["B10a"], s["B10b"]] if block_code == "B10" else [s[block_code]]


def _edge_distance(xs, ys, poly):
    """Distance from each point to the nearest edge (segment) of `poly`."""
    d = np.full(len(xs), np.inf)
    nxt = np.roll(poly, -1, axis=0)
    for (ax, ay), (bx, by) in zip(poly, nxt, strict=True):
        vx, vy = bx - ax, by - ay
        t = np.clip(((xs - ax) * vx + (ys - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        d = np.minimum(d, np.hypot(xs - (ax + t * vx), ys - (ay + t * vy)))
    return d


def _inset_inside(xs, ys, poly, margin):
    """Points inside `poly` and at least `margin` m from its edge."""
    inside = W.point_in_polygon(xs, ys, poly)
    if margin <= 0 or not inside.any():
        return inside
    return inside & (_edge_distance(xs, ys, poly) >= margin)


def _grid(poly, n, rng, jitter, margin, offset=(0.0, 0.0)):
    """Exactly n row-ordered points filling `poly` on a contour-row grid."""
    area = W.polygon_area(poly)
    spacing = math.sqrt(area / n)
    x0, y0 = poly.min(axis=0)
    x1, y1 = poly.max(axis=0)
    for _ in range(40):
        row_gap, along = spacing * 1.08, spacing / 1.08
        ys = np.arange(y0 + offset[1] * row_gap, y1, row_gap)
        pts, rows = [], []
        for r, yy in enumerate(ys):
            xs = np.arange(x0 + offset[0] * along + (r % 2) * along / 2, x1, along)
            pts.append(np.column_stack([xs, np.full(len(xs), yy)]))
            rows.append(np.full(len(xs), r))
        pts, rows = np.vstack(pts), np.concatenate(rows)
        keep = _inset_inside(pts[:, 0], pts[:, 1], poly, margin)
        pts, rows = pts[keep], rows[keep]
        if len(pts) >= n:
            break
        spacing *= 0.97
    # drop the surplus evenly, keeping row order
    pick = np.round(np.linspace(0, len(pts) - 1, n)).astype(int)
    pts, rows = pts[pick], rows[pick]
    pts = pts + rng.uniform(-jitter, jitter, pts.shape)
    return pts, rows


def _along_edge(poly, n, inset, rng):
    """n points spaced along the outline, `inset` m inside it (border planting)."""
    seg = np.diff(np.vstack([poly, poly[:1]]), axis=0)
    lengths = np.hypot(seg[:, 0], seg[:, 1])
    cum = np.concatenate([[0], np.cumsum(lengths)])
    targets = np.linspace(0, cum[-1], n, endpoint=False) + rng.uniform(0, cum[-1] / n)
    out = []
    centre = poly.mean(axis=0)
    for t in targets % cum[-1]:
        i = np.searchsorted(cum, t, side="right") - 1
        f = (t - cum[i]) / lengths[i]
        p = poly[i] + f * seg[i]
        towards = centre - p
        out.append(p + inset * towards / np.linalg.norm(towards))
    return np.array(out)


def place_block(block_code: str) -> list[Entity]:
    """Every plant of a pilot block: coffee, areca, shade trees, pepper vines."""
    # crc32, not hash(): Python randomises string hashes per process, and the simulator
    # and the twin must lay out exactly the same estate.
    rng = np.random.default_rng(SEED + zlib.crc32(block_code.encode()) % 1000)
    block = next(b for b in BLOCKS if b.code == block_code)
    counts = block_species_counts(block)
    polys = _poly_for(block_code)
    crop_poly = polys[0]  # B10: the open-sun part; the buffer is forest only
    entities: list[Entity] = []
    placed: dict[str, list[tuple[float, float, int]]] = {}

    # --- coffee: contour rows; Arabica on the higher (southern) side of mixed blocks
    n_coffee = sum(counts.get(v, 0) for v in COFFEE)
    pts, rows = _grid(crop_poly, n_coffee, rng, jitter=0.25, margin=2.0)
    order = np.lexsort((pts[:, 0], -pts[:, 1]))  # south first, then west to east
    pts, rows = pts[order], rows[order]
    varieties = [v for v in ("AR", "RB") if counts.get(v)]
    split = counts.get("AR", 0) if len(varieties) == 2 else 0
    for i, (p, r) in enumerate(zip(pts, rows, strict=True)):
        v = varieties[0] if (len(varieties) == 1 or i < split) else varieties[1]
        placed.setdefault(v, []).append((p[0], p[1], int(r)))

    # --- areca: own rows between the coffee (B3) or along the border (elsewhere)
    n_areca = counts.get("AN", 0)
    if n_areca:
        if n_areca > 500:
            a_pts, a_rows = _grid(
                crop_poly, n_areca, rng, jitter=0.2, margin=3.0, offset=(0.5, 0.5)
            )
        else:
            a_pts = _along_edge(crop_poly, n_areca, 3.0, rng)
            a_rows = np.zeros(n_areca, dtype=int)
        placed["AN"] = [(p[0], p[1], int(r)) for p, r in zip(a_pts, a_rows, strict=True)]

    # --- shade / native trees (B10: all in the forest buffer)
    tree_codes = [c for c in counts if SPECIES_CATEGORY[c] == "shade"]
    n_trees = sum(counts[c] for c in tree_codes)
    tree_poly = polys[1] if block_code == "B10" else crop_poly
    t_pts, _ = _grid(tree_poly, n_trees, rng, jitter=2.0, margin=3.4, offset=(0.3, 0.7))
    rng.shuffle(t_pts)  # species mixed through the block, not in bands
    i = 0
    for c in tree_codes:
        placed[c] = [(p[0], p[1], -1) for p in t_pts[i : i + counts[c]]]
        i += counts[c]

    # --- pepper vines: one support each (areca palms first, then shade trees, 2-4 per tree)
    n_pepper = counts.get("PP", 0)
    supports = [("AN", j) for j in range(len(placed.get("AN", [])))]
    supports += [(c, j) for c in tree_codes for j in range(len(placed[c]))]
    if n_pepper:
        chosen = [supports[j % len(supports)] for j in range(n_pepper)]
        placed["PP"] = []
        for k, (sc, j) in enumerate(chosen):
            sx, sy, _ = placed[sc][j]
            ang = (k * 2.399) % (2 * math.pi)  # golden-angle spread around the trunk
            placed["PP"].append((sx + 0.45 * math.cos(ang), sy + 0.45 * math.sin(ang), -1))
        support_of = chosen
    else:
        support_of = []

    # --- tags in walking order, then entities
    for code, pts_list in placed.items():
        arr = np.array([(x, y) for x, y, _ in pts_list])
        z = W.elevation(arr[:, 0], arr[:, 1])
        for seq, ((x, y, r), zz) in enumerate(zip(pts_list, z, strict=True), start=1):
            tag = f"{block_code}-{code}-{seq:05d}"
            cat = SPECIES_CATEGORY[code]
            if cat == "coffee":
                group = f"Coffee row {r + 1:03d}"
            elif code == "AN":
                group = "Areca palms"
            elif code == "PP":
                group = "Pepper vines"
            else:
                group = f"Shade trees · {SPECIES_NAME[code]}"
            attrs = {"species": code, "category": cat}
            if cat == "coffee":
                attrs["row"] = r + 1
            if code == "PP":
                sc, j = support_of[seq - 1]
                attrs["support"] = f"plant:{block_code}-{sc}-{j + 1:05d}"
            entities.append(
                Entity(
                    f"plant:{tag}",
                    "plant",
                    tag,
                    SPECIES_NAME[code],
                    block_code,
                    group,
                    x,
                    y,
                    float(zz),
                    attrs,
                )
            )
    return entities


def _core_layout() -> dict[str, tuple[float, float, float, float, float, str]]:
    """Building footprints inside the core: code -> (cx, cy, w, d, h, label)."""
    core = W.shapes()["CORE"]
    cx0, cy0 = core.min(axis=0)
    cx1, cy1 = core.max(axis=0)
    cols, rows = 5, 2
    out = {}
    for i, (code, w, d, h, label) in enumerate(BUILDINGS):
        col, row = i % cols, i // cols
        x = cx0 + (col + 0.5) * (cx1 - cx0) / cols
        y = cy1 - (row + 0.5) * (cy1 - cy0) / rows
        # pull towards the core centre until the footprint centre is inside
        cx, cy = core[:, 0].mean(), core[:, 1].mean()
        for _ in range(20):
            if W.point_in_polygon(np.array([x]), np.array([y]), core)[0]:
                break
            x, y = x + 0.15 * (cx - x), y + 0.15 * (cy - y)
        out[code] = (float(x), float(y), w, d, h, label)
    return out


def place_core_and_livestock() -> list[Entity]:
    layout = _core_layout()
    ents: list[Entity] = []

    def z(x, y):
        return float(W.elevation(np.array([x]), np.array([y]))[0])

    for code, (x, y, w, d, h, label) in layout.items():
        ents.append(
            Entity(
                f"building:{code}",
                "building",
                code,
                label,
                "CORE",
                "Buildings",
                x,
                y,
                z(x, y),
                {"width": w, "depth": d, "height": h},
            )
        )

    # machines: under the open processing shed and on the drying yard they stand inside the
    # footprint; elsewhere in a row on the apron in front (south) of their building, where
    # they can be seen. Valves at their block's edge nearest the reservoir; the pump at it.
    by_site: dict[str, list[str]] = {}
    for a in ASSETS:
        if not a.code.startswith("VALVE-") and a.site_code != "RESERVOIR":
            by_site.setdefault(a.site_code, []).append(a.code)
    machine_spot = {}
    for site, codes in by_site.items():
        bx, by, w, d, _, _ = layout[site]
        n = len(codes)
        if site in ("PROC", "DRY"):
            cols = math.ceil(math.sqrt(n * w / d))
            rows = math.ceil(n / cols)
            for k, code in enumerate(codes):
                cx, cy = k % cols, k // cols
                machine_spot[code] = (
                    bx - w / 2 + (cx + 0.5) * w / cols,
                    by + d / 2 - (cy + 0.5) * d / rows,
                )
        else:
            gap = min(4.5, (w + 6) / max(n, 1))
            for k, code in enumerate(codes):
                machine_spot[code] = (bx + (k - (n - 1) / 2) * gap, by - d / 2 - 4.0)
    res = W.reservoir().mean(axis=0)
    shapes = W.shapes()
    for a in ASSETS:
        if a.code.startswith("VALVE-"):
            b = a.code.split("-")[1]
            poly = shapes["B10a" if b == "B10" else b]
            x, y = poly[np.argmin(np.hypot(poly[:, 0] - res[0], poly[:, 1] - res[1]))]
            area, group = b, "Irrigation valves"
        elif a.site_code == "RESERVOIR":
            x, y = res + np.array([30.0, 0.0])
            area, group = "WATER", "Machines"
        else:
            x, y = machine_spot[a.code]
            area, group = "CORE", f"Machines · {a.asset_type.replace('_', ' ')}"
        ents.append(
            Entity(
                f"asset:{a.code}",
                "asset",
                a.code,
                a.name,
                area,
                group,
                float(x),
                float(y),
                z(x, y),
                {"asset_type": a.asset_type, "actuatable": a.actuatable, "site": a.site_code},
            )
        )

    # the scouting fleet (M8): the drone on its pad by the store, the rover beside it
    sx0, sy0, sw0, sd0, _, _ = layout["STORE"]
    for k, (code, name, kind) in enumerate(
        (
            ("DRONE-01", "Scouting drone (RGB + multispectral)", "scouting_drone"),
            ("ROVER-01", "Scouting rover (row cameras)", "scouting_rover"),
        )
    ):
        x, y = sx0 + sw0 / 2 + 4.0, sy0 - sd0 / 2 + 3.0 + 4.0 * k
        ents.append(
            Entity(
                f"asset:{code}",
                "asset",
                code,
                name,
                "CORE",
                "Machines · scouting",
                float(x),
                float(y),
                z(x, y),
                {"asset_type": kind, "actuatable": True, "site": "STORE"},
            )
        )

    # cattle: in the shed and its paddock; calves beside their mothers
    sx, sy, sw, sd, _, _ = layout["COWSHED"]
    pos = {}
    for i, c in enumerate(CATTLE):
        if c.dam_code and c.dam_code in pos and c.born_on.year >= 2026:
            x, y = pos[c.dam_code][0] + 1.6, pos[c.dam_code][1] + 0.8
        else:
            x, y = sx - sw / 2 + 3 + (i % 6) * 4.0, sy - sd / 2 - 6 - (i // 6) * 5.0
        pos[c.code] = (x, y)
        ents.append(
            Entity(
                f"animal:{c.code}",
                "animal",
                c.code,
                c.name,
                "CORE",
                "Cattle",
                x,
                y,
                z(x, y),
                {"sex": c.sex, "breed": c.breed, "born_on": c.born_on.isoformat()},
            )
        )
    cx, cy, cw, cd, _, _ = layout["COOP"]
    ents.append(
        Entity(
            "flock:HENS",
            "flock",
            "HENS",
            "Free-range layer flock (60)",
            "CORE",
            "Poultry",
            cx,
            cy - cd,
            z(cx, cy - cd),
            {"birds": 60},
        )
    )

    # hives along the corridor fence: the ridge-side (south) edge of the estate
    boundary = W.estate_boundary()
    south = boundary[boundary[:, 1] < np.percentile(boundary[:, 1], 18)]
    south = south[np.argsort(south[:, 0])]
    hives = hive_specs()
    idx = np.round(np.linspace(0, len(south) - 1, len(hives))).astype(int)
    for h, k in zip(hives, idx, strict=True):
        x, y = south[k] + np.array([0.0, 6.0])
        ents.append(
            Entity(
                f"hive:{h.code}",
                "hive",
                h.code,
                f"Hive {h.code}",
                "CORRIDOR",
                "Beehive fence",
                float(x),
                float(y),
                z(x, y),
                {"box": h.box_type, "installed_on": h.installed_on.isoformat()},
            )
        )
    return ents


def place_stations() -> list[Entity]:
    shapes = W.shapes()
    layout = _core_layout()
    res = W.reservoir().mean(axis=0)
    boundary = W.estate_boundary()
    south = boundary[boundary[:, 1] < np.percentile(boundary[:, 1], 18)]
    south = south[np.argsort(south[:, 0])]
    s2 = W.streams()["Stream 2"]
    ents = []
    for st in STATIONS:
        if st.site_code in shapes or st.site_code == "B10":
            poly = shapes["B10a" if st.site_code == "B10" else st.site_code]
            x, y = poly.mean(axis=0)
            area = st.site_code
        elif st.site_code in layout:
            bx, by, w, d, _, _ = layout[st.site_code]
            x, y, area = bx + w / 2 + 2, by, "CORE"
        elif st.site_code == "RESERVOIR":
            (x, y), area = res + np.array([-30.0, 0.0]), "WATER"
        elif st.site_code == "STREAM2":
            (x, y), area = s2[len(s2) // 2], "WATER"
        else:  # corridor
            n = int(st.code.split("-")[1])
            (x, y), area = (
                south[int((n - 0.5) / 4 * (len(south) - 1))] + np.array([0, 10.0]),
                "CORRIDOR",
            )
        z = float(W.elevation(np.array([x]), np.array([y]))[0])
        ents.append(
            Entity(
                f"station:{st.code}",
                "station",
                st.code,
                st.name,
                area,
                "Sensor stations",
                float(x),
                float(y),
                z,
                {"station_type": st.station_type, "measurements": list(st.measurements)},
            )
        )
    return ents


def place_workers(day) -> list[Entity]:
    """Where each worker is on `day`: workplace, or (in season) picking in a pilot block."""
    rng = np.random.default_rng(SEED + day.toordinal())
    layout = _core_layout()
    shapes = W.shapes()
    workplace = {
        "manager": "LAB",
        "supervisor": "PROC",
        "lab_technician": "LAB",
        "processing_operator": "PROC",
        "mechanic": "WORKSHOP",
        "nursery_keeper": "NURSERY",
        "livestock_keeper": "COWSHED",
        "driver": "WORKSHOP",
        "watchman": "HOUSING",
    }
    in_season = in_picking_season(day)
    ents = []
    for w in worker_specs():
        if w.employment_type == "seasonal" and not in_season:
            continue
        if w.role in ("picker", "field_worker"):
            block = PILOT_BLOCKS[int(rng.integers(0, len(PILOT_BLOCKS)))]
            poly = shapes["B10a" if block == "B10" else block]
            (x, y), area = _random_inside(poly, rng), block
            group, activity = "Workers in the field", "picking" if in_season else "field work"
        else:
            bx, by, bw, bd, _, _ = layout[workplace[w.role]]
            x, y = bx + rng.uniform(-bw / 3, bw / 3), by + rng.uniform(-bd / 3, bd / 3)
            area, group, activity = "CORE", "Staff at work", w.role.replace("_", " ")
        z = float(W.elevation(np.array([x]), np.array([y]))[0])
        ents.append(
            Entity(
                f"worker:{w.code}",
                "worker",
                w.code,
                w.full_name,
                area,
                group,
                float(x),
                float(y),
                z,
                {"role": w.role, "employment": w.employment_type, "activity": activity},
            )
        )
    return ents


def _random_inside(poly, rng):
    x0, y0 = poly.min(axis=0)
    x1, y1 = poly.max(axis=0)
    while True:
        x, y = rng.uniform(x0, x1), rng.uniform(y0, y1)
        if W.point_in_polygon(np.array([x]), np.array([y]), poly)[0]:
            return x, y


def place_all(day) -> list[Entity]:
    ents = []
    for b in PILOT_BLOCKS:
        ents += place_block(b)
    ents += place_core_and_livestock()
    ents += place_stations()
    ents += place_workers(day)
    return ents
