"""Phase 5: the AI brains (rule-based). See docs/plan-phase-5.md."""


def all_brains() -> list:
    """Every brain, in the order they're shown."""
    from coffwe.brains.harvest import HarvestBrain
    from coffwe.brains.herd import HerdBrain
    from coffwe.brains.pest import PestBrain
    from coffwe.brains.water import WaterBrain

    return [WaterBrain(), HarvestBrain(), PestBrain(), HerdBrain()]


def learned_brain(name: str):
    """Phase 6: a brain's learned version (None while it has none)."""
    from coffwe.brains import learned

    cls = learned.LEARNED.get(name)
    return cls() if cls else None


def by_engine(sit, brains: list) -> list:
    """Each brain as its engine setting says: its rules, or its learned version."""
    out = []
    for b in brains:
        if sit.policy.get(f"brain_{b.name}_engine", "rules") == "learned":
            b = learned_brain(b.name) or b
        out.append(b)
    return out
