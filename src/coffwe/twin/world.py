"""The virtual estate: organic block shapes and terrain, in local metres.

Coordinates: x east, y north, metres, origin at the estate centre; z is elevation in
metres above sea level. No real-world map -- COFFWE is imaginary.

Shapes. The layout keeps the concept sketch's arrangement (five terraced rows from the
ridge down to the entrance, the core in the middle row) but bends every boundary with
one smooth **domain warp** -- a displacement field applied to every vertex of every
shape. Because neighbouring blocks share the same field, shared edges bend
identically: organic outlines with no gaps or overlaps. The warp nudges areas, so
block widths are corrected iteratively until each block is back to its true acreage.

Terrain. Elevation follows the blocks' own ranges -- the ridge (B10, ~1,300 m) to the
south, the stream-side entrance (B1-B3, ~1,200 m) to the north -- plus gentle
smooth noise for hillocks and a valley carved along Stream 2 through B5.
"""

import math
from functools import cache

import numpy as np

from coffwe.estate_data import BLOCKS

ACRE_M2 = 4046.86
ROW_HEIGHT_M = 112.0
ROAD_M = 8.0
EDGE_STEP_M = 4.0  # densify edges so they can bend smoothly
WARP_SEED = 20261201
# Rows from the ridge (south) to the entrance (north), west to east, as in the sketch.
ROWS: list[list[tuple[str, float]]] = [
    [("B10a", 4.0), ("B10b", 3.0)],  # open-sun trial | forest buffer
    [("B8", 7.0), ("B9", 9.0)],
    [("B6", 7.0), ("CORE", 6.0), ("B7", 8.0)],
    [("B4", 8.0), ("B5", 6.0)],
    [("B1", 5.0), ("B2", 6.0), ("B3", 7.0)],
]
TARGET_ACRES = {code: acres for row in ROWS for code, acres in row}


# --- the warp ----------------------------------------------------------------------


@cache
def _warp_waves() -> list[tuple[float, float, float, float, float]]:
    """A handful of random smooth waves (amplitude m, kx, ky, phase, axis)."""
    rng = np.random.default_rng(WARP_SEED)
    waves = []
    for axis in (0, 1):
        for _ in range(4):
            wavelength = rng.uniform(160, 420)
            angle = rng.uniform(0, math.pi)
            k = 2 * math.pi / wavelength
            waves.append(
                (
                    rng.uniform(5, 11),
                    k * math.cos(angle),
                    k * math.sin(angle),
                    rng.uniform(0, 2 * math.pi),
                    axis,
                )
            )
    return waves


def warp(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Smooth displacement (gentle enough to never fold shapes over themselves)."""
    dx, dy = np.zeros_like(x, dtype=float), np.zeros_like(y, dtype=float)
    for amp, kx, ky, phase, axis in _warp_waves():
        d = amp * np.sin(kx * x + ky * y + phase)
        if axis == 0:
            dx += d
        else:
            dy += d
    return x + dx, y + dy


# --- polygons ----------------------------------------------------------------------


def polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2)


def _rect_ring(x0, y0, x1, y1) -> np.ndarray:
    """Rectangle outline densified to EDGE_STEP_M (counter-clockwise)."""

    def edge(a, b):
        n = max(2, int(math.dist(a, b) / EDGE_STEP_M))
        return [
            (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            for t in np.linspace(0, 1, n, endpoint=False)
        ]

    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts = []
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        pts += edge(a, b)
    return np.array(pts)


def _cells(widths: dict[str, float]) -> dict[str, tuple[float, float, float, float]]:
    n = len(ROWS)
    total_h = n * ROW_HEIGHT_M + (n - 1) * ROAD_M
    cells = {}
    for r, row in enumerate(ROWS):
        y0 = -total_h / 2 + r * (ROW_HEIGHT_M + ROAD_M)
        row_w = sum(widths[c] for c, _ in row) + ROAD_M * (len(row) - 1)
        x = -row_w / 2
        for code, _ in row:
            cells[code] = (x, y0, x + widths[code], y0 + ROW_HEIGHT_M)
            x += widths[code] + ROAD_M
    return cells


@cache
def shapes() -> dict[str, np.ndarray]:
    """Every cell's organic outline (N x 2 array, metres), each at its true acreage."""
    widths = {code: acres * ACRE_M2 / ROW_HEIGHT_M for code, acres in TARGET_ACRES.items()}
    for _ in range(8):  # warp, measure, correct widths, repeat
        out = {}
        for code, cell in _cells(widths).items():
            ring = _rect_ring(*cell)
            wx, wy = warp(ring[:, 0], ring[:, 1])
            out[code] = np.column_stack([wx, wy])
        errors = {c: polygon_area(p) / (TARGET_ACRES[c] * ACRE_M2) for c, p in out.items()}
        if max(abs(e - 1) for e in errors.values()) < 0.002:
            break
        widths = {c: w / errors[c] for c, w in widths.items()}
    return out


@cache
def estate_boundary() -> np.ndarray:
    """The estate's outer boundary: hugs every block with a margin, organically smooth.

    Rasterise the union of all shapes, dilate it by the margin (distance transform),
    measure the outline's radius in 720 directions from the centre, then smooth that
    radius -- first a moving *maximum* (so the boundary never cuts into a block), then
    a moving average (so it reads as a natural, irregular estate edge).
    """
    from scipy.ndimage import distance_transform_edt

    s = shapes()
    pad, cell = 12.0, 3.0
    allpts = np.vstack(list(s.values()))
    x0, y0 = allpts.min(axis=0) - 3 * pad
    x1, y1 = allpts.max(axis=0) + 3 * pad
    gx, gy = np.meshgrid(np.arange(x0, x1, cell), np.arange(y0, y1, cell))
    mask = np.zeros(gx.shape, dtype=bool)
    for poly in s.values():
        mask |= point_in_polygon(gx, gy, poly)
    land = distance_transform_edt(~mask) * cell <= pad

    cx, cy = float(allpts[:, 0].mean()), float(allpts[:, 1].mean())
    angles = np.linspace(0, 2 * math.pi, 720, endpoint=False)
    radii = np.arange(0, math.hypot(x1 - x0, y1 - y0) / 2, 1.0)
    r = np.zeros(len(angles))
    for i, a in enumerate(angles):
        px, py = cx + radii * math.cos(a), cy + radii * math.sin(a)
        ix = np.clip(((px - x0) / cell).astype(int), 0, land.shape[1] - 1)
        iy = np.clip(((py - y0) / cell).astype(int), 0, land.shape[0] - 1)
        hits = np.flatnonzero(land[iy, ix])
        r[i] = radii[hits[-1]] if len(hits) else 0.0

    def circular(fn, values, half):
        padded = np.concatenate([values[-half:], values, values[:half]])
        win = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
        return fn(win, axis=1)

    r = circular(np.max, r, 6)  # never cut into a block
    r = circular(np.mean, r, 10)  # then soften
    return np.column_stack([cx + r * np.cos(angles), cy + r * np.sin(angles)])


def point_in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorised ray casting: which of the points (x, y) lie inside `poly`."""
    inside = np.zeros(np.shape(x), dtype=bool)
    px, py = poly[:, 0], poly[:, 1]
    qx, qy = np.roll(px, -1), np.roll(py, -1)
    for ax, ay, bx, by in zip(px, py, qx, qy, strict=True):
        crosses = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = ax + (y - ay) * (bx - ax) / (by - ay)
        inside ^= crosses & (x < xint)
    return inside


# --- water ---------------------------------------------------------------------------


@cache
def streams() -> dict[str, np.ndarray]:
    s = shapes()
    north = max(p[:, 1].max() for p in s.values())
    west = min(p[:, 0].min() for p in s.values())
    east = max(p[:, 0].max() for p in s.values())
    b5 = s["B5"]
    b5x = float((b5[:, 0].min() + b5[:, 0].max()) / 2)
    south = min(p[:, 1].min() for p in s.values())
    t = np.linspace(0, 1, 60)
    s1 = np.column_stack([west - 60 + (east - west + 120) * t, north + 22 + 8 * np.sin(t * 7)])
    s2 = np.column_stack(
        [b5x + 18 * np.sin(t * 5) + 10, south - 30 + (north + 22 - south + 30) * t]
    )
    out = {}
    for name, line in (("Stream 1", s1), ("Stream 2", s2)):
        wx, wy = warp(line[:, 0], line[:, 1])
        out[name] = np.column_stack([wx, wy])
    return out


@cache
def reservoir() -> np.ndarray:
    s = shapes()
    b1 = s["B1"]
    cx, cy = float(b1[:, 0].min()) - 38, float(b1[:, 1].max()) + 30
    a = np.linspace(0, 2 * math.pi, 40, endpoint=False)
    r = 26 + 4 * np.sin(3 * a) + 2 * np.cos(5 * a)
    return np.column_stack([cx + 1.4 * r * np.cos(a), cy + 0.8 * r * np.sin(a)])


# --- terrain -------------------------------------------------------------------------


@cache
def _row_profile() -> tuple[np.ndarray, np.ndarray]:
    """Elevation at each row's centre line (mean of its blocks' ranges)."""
    by_code = {b.code: b for b in BLOCKS}
    s = shapes()
    ys, zs = [], []
    for row in ROWS:
        codes = [c for c, _ in row if c != "CORE"]
        blocks = [by_code["B10" if c.startswith("B10") else c] for c in codes]
        zs.append(float(np.mean([(b.elevation_min_m + b.elevation_max_m) / 2 for b in blocks])))
        ys.append(float(np.mean([s[c][:, 1].mean() for c, _ in row])))
    order = np.argsort(ys)
    return np.array(ys)[order], np.array(zs)[order]


def elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Terrain height (m a.s.l.) anywhere, including the levelled building terraces."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    z = natural_elevation(x, y)
    ter = terraces()
    if not ter:
        return z
    # Every spot belongs to the terrace of the building whose footprint is nearest (so two
    # neighbouring terraces at different levels meet in a step, like a retaining wall).
    near = np.full(np.shape(x), np.inf)
    owner = np.zeros(np.shape(x), dtype=int)
    weight = np.zeros(np.shape(x))
    for i, (cx, cy, fw, fd, hw, hd_n, hd_s, _level) in enumerate(ter):
        foot = np.hypot(np.maximum(np.abs(x - cx) - fw, 0), np.maximum(np.abs(y - cy) - fd, 0))
        dy = np.maximum(np.maximum(y - cy - hd_n, cy - hd_s - y), 0)
        d = np.hypot(np.maximum(np.abs(x - cx) - hw, 0), dy)
        t = np.clip(d / TERRACE_BLEND_M, 0, 1)
        w = 1 - t * t * (3 - 2 * t)  # smoothstep: 1 on the terrace, easing to 0
        take = foot < near
        near, owner, weight = (
            np.where(take, foot, near),
            np.where(take, i, owner),
            np.where(take, w, weight),
        )
    level = np.array([t[-1] for t in ter])[owner]
    return z * (1 - weight) + level * weight


# Each building stands on a level terrace cut into the slope, as on a real hill estate:
# the footprint plus a margin wider than the terrain grid's step (so the 3D ground stays
# flat right up to the walls), plus the apron in front where its machines stand.
TERRACE_MARGIN_M = 6.0
TERRACE_APRON_M = 8.0
TERRACE_BLEND_M = 14.0


@cache
def terraces() -> list[tuple[float, float, float, float, float, float]]:
    """(cx, cy, footprint half-w, half-d, terrace half-w, half-d north, half-d south,
    level) per building."""
    from coffwe.twin.placement import _core_layout  # placement builds on this module

    out = []
    for x, y, w, d, _h, _label in _core_layout().values():
        level = float(natural_elevation(np.array([x]), np.array([y]))[0])
        m = TERRACE_MARGIN_M
        out.append((x, y, w / 2, d / 2, w / 2 + m, d / 2 + m, d / 2 + m + TERRACE_APRON_M, level))
    return out


def natural_elevation(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The hillside before any terracing."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ys, zs = _row_profile()
    # Smooth through the row centres; keep climbing beyond the ridge, falling past the entrance.
    slope_s = (zs[1] - zs[0]) / (ys[1] - ys[0])
    slope_n = (zs[-1] - zs[-2]) / (ys[-1] - ys[-2])
    base = np.interp(y, ys, zs)
    base = np.where(y < ys[0], zs[0] + (y - ys[0]) * slope_s * 1.3, base)
    base = np.where(y > ys[-1], zs[-1] + (y - ys[-1]) * slope_n * 0.8, base)
    hills = (
        3.5 * np.sin(x / 61 + 0.7) * np.cos(y / 47 - 1.1)
        + 2.0 * np.sin(x / 23 + y / 37)
        + 1.2 * np.cos(x / 13 - y / 19)
    )
    # Stream 2's valley: a trough a few metres deep along its course through B5.
    s2 = streams()["Stream 2"]
    d = np.full(np.shape(x), np.inf)
    for (ax, ay), (bx, by) in zip(s2[:-1], s2[1:], strict=True):
        vx, vy = bx - ax, by - ay
        t = np.clip(((x - ax) * vx + (y - ay) * vy) / (vx * vx + vy * vy), 0, 1)
        d = np.minimum(d, np.hypot(x - (ax + t * vx), y - (ay + t * vy)))
    valley = -7.0 * np.exp(-((d / 28.0) ** 2))
    return base + hills + valley


def terrain_grid(step: float = 6.0, margin: float = 120.0) -> dict:
    """A height grid covering the estate and its surroundings, for the 3D view."""
    b = estate_boundary()
    x0, y0 = b.min(axis=0) - margin
    x1, y1 = b.max(axis=0) + margin
    xs = np.arange(x0, x1 + step, step)
    ys = np.arange(y0, y1 + step, step)
    gx, gy = np.meshgrid(xs, ys)
    z = elevation(gx, gy)
    return {
        "x0": float(x0),
        "y0": float(y0),
        "step": step,
        "nx": len(xs),
        "ny": len(ys),
        "z": np.round(z, 2).ravel().tolist(),
        "z_min": float(z.min()),
        "z_max": float(z.max()),
    }
