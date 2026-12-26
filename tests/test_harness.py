"""Phase 6 M1: the fast harness's stand-ins, and the pickers' faster bush search."""

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np

from coffwe.learn.harness import SOIL_ERROR_SD, EmulatedSoil


def test_the_emulated_soil_errs_like_the_real_twin():
    soil = EmulatedSoil(np.random.default_rng(1))
    truth = soil.wp + 0.4 * (soil.fc - soil.wp)  # (40% available in every block)
    errs, avail = [], []
    for _ in range(3000):
        soil.see(truth)
        est = soil.estimate()
        errs.append([est[b]["soil_moisture"][0] - truth[i] for i, b in enumerate(soil.blocks)])
        avail.append(est[soil.blocks[0]]["available_water"][0])
    e = np.array(errs)
    assert abs(e.mean()) < 0.0005  # no bias
    assert abs(e.std() - SOIL_ERROR_SD) < 0.0006  # the real twin's spread
    lag1 = np.corrcoef(e[1:, 0], e[:-1, 0])[0, 1]
    assert 0.8 < lag1 < 0.97  # persistent, as the real twin's error is
    assert abs(np.mean(avail) - 0.4) < 0.02  # available water from the same soil model


def _plain_far_corner(world, estate, a, idx):
    """The pickers' original far-corner search (a plain loop), for comparison."""
    from coffwe.sim.agents import REPICK_DAYS

    ripe = [
        int(j)
        for j in idx
        if j not in world.claimed
        and world._ripe_on(estate, int(j)) >= 0.05
        and (
            world.picked_on.get(int(j)) is None
            or (world.today - world.picked_on[int(j)]).days >= REPICK_DAYS
        )
    ]
    if not ripe:
        return None
    return min(
        ripe, key=lambda j: (estate.plants.x[j] - a.x) ** 2 + (estate.plants.y[j] - a.y) ** 2
    )


def test_the_faster_bush_search_picks_the_same_bush():
    """Vectorizing the far-corner search must not change a single choice (ties included)."""
    from coffwe.sim.agents import AgentWorld

    rng = np.random.default_rng(7)
    for trial in range(40):
        n = 400
        plants = SimpleNamespace(
            x=np.round(rng.uniform(0, 50, n), 1),  # (rounded: ties happen)
            y=np.round(rng.uniform(0, 50, n), 1),
            cherry_kg=rng.choice([0.0, 0.02, 0.3, 1.2], n),
            ripe_share=rng.choice([0.0, 0.1, 0.5, 1.0], n),
            alive=np.ones(n, bool),
        )
        estate = SimpleNamespace(plants=plants)
        idx = np.arange(n)
        world = AgentWorld.__new__(AgentWorld)
        world.today = date(2027, 1, 20)
        world.claimed = set(int(j) for j in rng.choice(n, 30, replace=False))
        world.picked_on = {
            int(j): world.today - timedelta(days=int(rng.integers(0, 20)))
            for j in rng.choice(n, 80, replace=False)
        }
        world._units = {"B1-AR": (idx, None)}
        a = SimpleNamespace(x=float(rng.uniform(0, 50)), y=float(rng.uniform(0, 50)))
        expect = _plain_far_corner(world, estate, a, idx)

        class NoNearby:  # (force the far-corner path: the 60 nearest have nothing)
            def query(self, xy, k):
                return None, np.array([], dtype=int)

        world._units = {"B1-AR": (idx, NoNearby())}
        got = world._next_bush(estate, a, "B1-AR")
        assert got == expect, trial


def test_every_replanting_cause_fits_the_books():
    """Phase 6 M1: "gap filling, with the rains (planting no. 2)" didn't fit plant_events.cause
    (40 characters), and the estate's books stopped in the rains."""
    from coffwe.db.models import PlantEvent

    width = PlantEvent.__table__.c.cause.type.length
    for cause in (
        "gap filling, with the rains",
        "gap filling, hand-watered",
        "gap filling (your order)",
    ):
        assert len(f"{cause} (planting no. 99)") <= width
