"""Phase 5: the AI brains (rule-based). See docs/plan-phase-5.md."""


def all_brains() -> list:
    """Every brain, in the order they're shown."""
    from coffwe.brains.harvest import HarvestBrain
    from coffwe.brains.herd import HerdBrain
    from coffwe.brains.pest import PestBrain
    from coffwe.brains.water import WaterBrain

    return [WaterBrain(), HarvestBrain(), PestBrain(), HerdBrain()]
