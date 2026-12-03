"""How people, animals and vehicles get around the estate: a walkable network.

The estate's 5 m terrain grid becomes a graph: each cell links to its 8 neighbours,
the link's cost is its length times how hard that ground is to cross --

    estate roads and margins  1.0   (the cleared ground between blocks, the core yard)
    inside a block            1.8   (walking between bush rows, uphill and down)
    building footprints       4.0   (go round, not through)
    outside the fence, water  --    (no way through; the main gate is the exception)

Shortest routes from about 30 "hubs" -- building doors, each block's collection point,
the paddock, the gate, the hive fence -- are precomputed once (Dijkstra, scipy), so any
trip that starts or ends at a hub is an instant lookup. The network is rebuilt when an
estate is loaded (it's derived from the world, so it isn't checkpointed).
"""

from functools import cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from coffwe.twin import world as W

COST = {"ground": 1.0, "block": 1.8, "building": 4.0}


class PathNet:
    def __init__(self) -> None:
        from coffwe.twin.placement import _core_layout
        from coffwe.twin.worldstore import ESTATE_GROUND, RESERVOIR, world_payload

        w = world_payload()
        t = w["terrain"]
        self.x0, self.y0, self.step = t["x0"], t["y0"], t["step"]
        self.nx, self.ny = t["nx"], t["ny"]
        cls = np.array(t["cls"]).reshape(self.ny, self.nx)
        blocks = w["blocks"]
        core_i = [i for i, b in enumerate(blocks) if b["code"] == "CORE"]
        cost = np.full(cls.shape, np.inf)
        cost[cls == ESTATE_GROUND] = COST["ground"]
        for i, _b in enumerate(blocks):
            cost[cls == i] = COST["ground"] if i in core_i else COST["block"]
        cost[cls == RESERVOIR] = np.inf
        gx, gy = self.grid_xy()
        for x, y, bw, bd, _h, _ in _core_layout().values():
            inside = (np.abs(gx - x) < bw / 2) & (np.abs(gy - y) < bd / 2)
            cost[inside & np.isfinite(cost)] = COST["building"]
        # the main gate: a lane north from the estate road past Stream 1 to the outside world
        self.gate_inside, self.gate_outside = self._gate(cls, cost)
        self.cost = cost
        self.graph = self._graph(cost)
        self.hubs: dict[str, tuple[float, float]] = {}
        self._hub_nodes: list[int] = []
        self._dist = self._pred = None

    # --- grid <-> metres ----------------------------------------------------------------

    def grid_xy(self):
        xs = self.x0 + self.step * np.arange(self.nx)
        ys = self.y0 + self.step * np.arange(self.ny)
        return np.meshgrid(xs, ys)

    def node(self, x: float, y: float) -> int:
        i = int(np.clip(round((x - self.x0) / self.step), 0, self.nx - 1))
        j = int(np.clip(round((y - self.y0) / self.step), 0, self.ny - 1))
        n = j * self.nx + i
        if not np.isfinite(self.cost.flat[n]):  # snap to the nearest walkable cell
            n = self._nearest_walkable(i, j)
        return n

    def xy(self, n: int) -> tuple[float, float]:
        j, i = divmod(n, self.nx)
        return self.x0 + i * self.step, self.y0 + j * self.step

    def _nearest_walkable(self, i: int, j: int) -> int:
        ok = np.argwhere(np.isfinite(self.cost))
        d = (ok[:, 0] - j) ** 2 + (ok[:, 1] - i) ** 2
        jj, ii = ok[int(np.argmin(d))]
        return int(jj * self.nx + ii)

    def _gate(self, cls, cost) -> tuple[tuple[float, float], tuple[float, float]]:
        """Open a lane from the northernmost estate road straight out to the north edge."""
        gx, gy = self.grid_xy()
        ground = np.argwhere(np.isfinite(cost) & (cls == -2))
        j, i = ground[np.argmax(ground[:, 0])]  # northernmost walkable ground cell
        for jj in range(j, self.ny):
            cost[jj, i] = COST["ground"]
        inside = (float(gx[j, i]), float(gy[j, i]))
        outside = (float(gx[self.ny - 1, i]), float(gy[self.ny - 1, i]))
        return inside, outside

    def _graph(self, cost: np.ndarray) -> csr_matrix:
        rows, cols, w = [], [], []
        idx = np.arange(self.nx * self.ny).reshape(self.ny, self.nx)
        for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = idx[max(0, -dj) : self.ny - max(0, dj), max(0, -di) : self.nx - max(0, di)]
            b = idx[max(0, dj) :, max(0, di) : self.nx + min(0, di) or None][
                : a.shape[0], : a.shape[1]
            ]
            ca, cb = cost.flat[a.ravel()], cost.flat[b.ravel()]
            ok = np.isfinite(ca) & np.isfinite(cb)
            length = self.step * (np.sqrt(2) if di and dj else 1.0)
            wt = length * (ca[ok] + cb[ok]) / 2
            rows += [a.ravel()[ok], b.ravel()[ok]]
            cols += [b.ravel()[ok], a.ravel()[ok]]
            w += [wt, wt]
        n = self.nx * self.ny
        return csr_matrix(
            (np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
        )

    # --- hubs and routes ------------------------------------------------------------------

    def set_hubs(self, hubs: dict[str, tuple[float, float]]) -> None:
        self.hubs = dict(hubs)
        self._hub_names = list(self.hubs)
        self._hub_nodes = [self.node(*xy) for xy in self.hubs.values()]
        self._dist, self._pred = dijkstra(
            self.graph, indices=self._hub_nodes, return_predecessors=True
        )

    def route(self, a: tuple[float, float], b: tuple[float, float]) -> list[tuple[float, float]]:
        """Waypoints from a to b through the hub whose trees cover them best."""
        na, nb = self.node(*a), self.node(*b)
        # the hub that minimises dist(hub, a) + dist(hub, b): exact when either end is a hub
        k = int(np.argmin(self._dist[:, na] + self._dist[:, nb]))
        if not np.isfinite(self._dist[k, na] + self._dist[k, nb]):
            return [a, b]  # (shouldn't happen on a connected estate)
        to_a = self._walk_back(k, na)  # hub -> a
        to_b = self._walk_back(k, nb)  # hub -> b
        # a -> hub -> b, dropping the shared stretch near the hub
        common = 0
        while common < min(len(to_a), len(to_b)) and to_a[common] == to_b[common]:
            common += 1
        nodes = list(reversed(to_a[max(common - 1, 0) :])) + to_b[common:]
        pts = [self.xy(n) for n in nodes]
        return _simplify([a, *pts, b])

    def _walk_back(self, k: int, n: int) -> list[int]:
        pred = self._pred[k]
        out = [n]
        while pred[n] >= 0:
            n = int(pred[n])
            out.append(n)
        out.reverse()  # hub ... n
        return out

    def __getstate__(self):  # never pickled: rebuilt from the world on load
        raise TypeError("PathNet is rebuilt, not checkpointed")


def _simplify(pts: list[tuple[float, float]], keep_every: int = 3) -> list[tuple[float, float]]:
    """Keep the corners and every few cells: smooth enough to walk, light to store."""
    if len(pts) <= 3:
        return pts
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        (ax, ay), (bx, by), (cx, cy) = pts[i - 1], pts[i], pts[i + 1]
        turn = abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx)) > 1e-6
        if turn or i % keep_every == 0:
            out.append(pts[i])
    out.append(pts[-1])
    return out


@cache
def pathnet() -> PathNet:
    return PathNet()


def length(path: list[tuple[float, float]]) -> float:
    return float(
        sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:], strict=False))
    )


def elevation_at(x: float, y: float) -> float:
    return float(W.elevation(np.array([x]), np.array([y]))[0])
