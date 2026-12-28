"""The estate manager's standing policies -- the rules a real manager sets and changes.

Every policy has a default equal to how the estate has always been run (the Phase 2
constants), so an estate whose policies you never touch behaves exactly as before. A
"policy" control in the book changes some of them from a date on; the latest change
to each setting wins. Each model reads the policy in force on the day it decides.
"""

from datetime import date

from coffwe.sim.harvest import NO_PICKING_RAIN_MM
from coffwe.sim.livestock import HARVEST_LEAVE_KG, HARVEST_MIN_GAP_DAYS, HARVEST_MIN_KG
from coffwe.sim.machines import PREVENTIVE_SERVICE_DAY
from coffwe.sim.management import (
    BACKING_AFTER_DAYS,
    BACKING_IRRIGATION_MM,
    BEAUVERIA_GAP_DAYS,
    BLOSSOM_IRRIGATION_MM,
    BORDEAUX_GAP_DAYS,
    CBB_THRESHOLD,
    MIN_PICKABLE_KG_PER_PLANT,
    RUST_RISK_THRESHOLD,
    RUST_THRESHOLD,
)

# key: (group, label, default, help)
POLICIES: dict[str, tuple[str, str, object, str]] = {
    # --- harvest & workers
    "picking_days": (
        "Harvest & workers",
        "Picking days",
        [0, 1, 2, 3, 4, 5],
        "Weekdays the pickers work (0 = Monday ... 6 = Sunday)",
    ),
    "max_pickers": (
        "Harvest & workers",
        "Most pickers a day",
        None,
        "Cap on pickers sent out a day (empty = everyone available)",
    ),
    "block_priority": (
        "Harvest & workers",
        "Block priority",
        {},
        'Weights for sharing pickers between blocks, e.g. {"B8": 2}',
    ),
    "picking_rain_cutoff_mm": (
        "Harvest & workers",
        "No picking above (mm rain)",
        NO_PICKING_RAIN_MM,
        "A day this wet, the crews stay in",
    ),
    "ripe_threshold_kg_per_plant": (
        "Harvest & workers",
        "Pick a block from (kg ripe/bush)",
        MIN_PICKABLE_KG_PER_PLANT,
        "Below this a picking round isn't worth it",
    ),
    "weekly_day_off": (
        "Harvest & workers",
        "Weekly day off",
        6,
        "Workers' day off (0 = Monday ... 6 = Sunday); watch and cattle work daily",
    ),
    # --- water
    "robusta_blossom_by": (
        "Water",
        "Robusta blossom irrigation by",
        [2, 20],
        "Month, day: irrigate Robusta blocks still unblossomed by then",
    ),
    "arabica_blossom_by": (
        "Water",
        "Arabica blossom irrigation by",
        [3, 10],
        "Month, day: irrigate Arabica blocks still unblossomed by then",
    ),
    "blossom_mm": ("Water", "Blossom irrigation (mm)", BLOSSOM_IRRIGATION_MM, ""),
    "backing_mm": (
        "Water",
        "Backing irrigation (mm)",
        BACKING_IRRIGATION_MM,
        "A second watering to set the fruit, if no rain came",
    ),
    "backing_after_days": ("Water", "Backing after (days)", BACKING_AFTER_DAYS, ""),
    "dry_irrigation": (
        "Water",
        "Dry-season irrigation",
        False,
        "Water blocks whose soil water stress passes the threshold",
    ),
    "dry_stress_threshold": (
        "Water",
        "... when stress above (0-1)",
        0.6,
        "Soil-water stress (1 - Ks): 0 none, 1 at wilting point",
    ),
    "dry_irrigation_mm": ("Water", "... this much (mm)", 20.0, ""),
    "dry_min_gap_days": ("Water", "... at most every (days)", 10, ""),
    "reservoir_reserve_m3": (
        "Water",
        "Keep in the reservoir (m3)",
        1000.0,
        "Dry-season irrigation and orders stop at this reserve",
    ),
    # --- pests & disease
    "ipm": ("Pests & disease", "Integrated pest management", True, "Scouting-based spraying"),
    "scouting_mode": (
        "Pests & disease",
        "Scouting by",
        "people",
        "people, machines (a drone and a rover look at every bush weekly) or both (M8)",
    ),
    "rust_threshold": (
        "Pests & disease",
        "Bordeaux when rusted leaves above",
        RUST_THRESHOLD,
        "Share of scouted Arabica leaves with rust",
    ),
    "rust_risk_threshold": (
        "Pests & disease",
        "... and infection weather above",
        RUST_RISK_THRESHOLD,
        "Weighted leaf-wet hours over 14 days",
    ),
    "borer_threshold": (
        "Pests & disease",
        "Beauveria when bored berries above",
        CBB_THRESHOLD,
        "Share of scouted berries bored",
    ),
    "bordeaux_gap_days": (
        "Pests & disease",
        "Bordeaux at most every (days)",
        BORDEAUX_GAP_DAYS,
        "",
    ),
    "beauveria_gap_days": (
        "Pests & disease",
        "Beauveria at most every (days)",
        BEAUVERIA_GAP_DAYS,
        "",
    ),
    "gleaning": (
        "Pests & disease",
        "Glean fallen berries after harvest",
        True,
        "Field hygiene against the berry borer's off-season reservoir",
    ),
    "stem_borer_uprooting": (
        "Pests & disease",
        "Uproot stem-borer bushes when found",
        True,
        "Scouts find them; the gang uproots and burns them",
    ),
    "wilt_vine_removal": (
        "Pests & disease",
        "Remove wilting pepper vines",
        True,
        "Pull and burn quick-wilt vines when scouts find them",
    ),
    # --- hives & cattle
    "hive_round_day": ("Hives & cattle", "Beekeeper's day", 5, "0 = Monday ... 6 = Sunday"),
    "honey_min_kg": ("Hives & cattle", "Harvest a hive holding at least (kg)", HARVEST_MIN_KG, ""),
    "honey_leave_kg": ("Hives & cattle", "Leave the bees (kg)", HARVEST_LEAVE_KG, ""),
    "honey_min_gap_days": (
        "Hives & cattle",
        "Harvest a hive at most every (days)",
        HARVEST_MIN_GAP_DAYS,
        "",
    ),
    "sugar_feeding": (
        "Hives & cattle",
        "Sugar-feed hungry colonies",
        False,
        "On the beekeeper's round, feed colonies low on stores",
    ),
    "sugar_feed_below_kg": ("Hives & cattle", "... when stores below (kg)", 0.6, ""),
    "sugar_feed_kg": ("Hives & cattle", "... this much syrup (kg sugar)", 0.5, ""),
    # --- soil
    "soil_test_month": (
        "Soil & fertilizer",
        "Yearly soil tests in month",
        3,
        "The lab tests every block in the first week of this month (0 = never)",
    ),
    # --- machines
    "preventive_service_day": (
        "Machines",
        "Pre-season service on",
        list(PREVENTIVE_SERVICE_DAY),
        "Month, day",
    ),
    # --- AI brains (Phase 5): who decides each area. "off" = the estate's own (baseline)
    # manager; "advise" or "act" = the brain owns it (the baseline stops), proposing to the
    # Inbox or acting within its limits.
    "brain_water": ("AI brains", "Water brain", "off", "Irrigation: off / advise / act"),
    "brain_harvest": ("AI brains", "Harvest brain", "off", "Picking crews: off / advise / act"),
    "brain_pest": ("AI brains", "Pest brain", "off", "Sprays and gleaning: off / advise / act"),
    "brain_herd": (
        "AI brains",
        "Herd, hives & machines brain",
        "off",
        "Hive feeding and harvests, machine service: off / advise / act",
    ),
    # Phase 6: how each brain decides -- its Phase 5 rules, or its learned version (models
    # trained on simulated seasons; the same orders, limits, evidence and Inbox)
    **{
        f"brain_{a}_engine": ("AI brains", f"{label} brain decides by", "rules", "rules / learned")
        for a, label in (
            ("water", "Water"),
            ("harvest", "Harvest"),
            ("pest", "Pest"),
            ("herd", "Herd"),
        )
    },
}

# Set by the brains themselves, not by you (so not on the Policies page): a brain that is on
# takes over its area only once it is ready -- it has the estimates its rules need. Until then
# the baseline keeps doing the job (P5 M4: a brain switched on with a cold twin sent no crews
# for three days while the cherry ripened).
READY = {f"brain_{a}_ready": False for a in ("water", "harvest", "pest", "herd")}

DEFAULTS = {k: v[2] for k, v in POLICIES.items()} | READY
BRAIN_LEVELS = ("off", "advise", "act")
BRAIN_ENGINES = ("rules", "learned")
CHOICES = {
    "scouting_mode": ("people", "machines", "both"),
    **{k: BRAIN_LEVELS for k in ("brain_water", "brain_harvest", "brain_pest", "brain_herd")},
    **{f"brain_{a}_engine": BRAIN_ENGINES for a in ("water", "harvest", "pest", "herd")},
}


def validate(params: dict) -> dict:
    out = {}
    for k, v in params.items():
        if k not in POLICIES and k not in READY:
            raise ValueError(f"unknown policy {k!r}")
        d = POLICIES[k][2] if k in POLICIES else READY[k]
        if isinstance(d, bool):
            v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
        elif isinstance(d, (int, float)) and not isinstance(d, bool):
            v = type(d)(v)
        elif d is None:
            v = None if v in (None, "", 0) else int(v)
        elif isinstance(d, str):
            v = str(v).strip().lower()
            if k in CHOICES and v not in CHOICES[k]:
                raise ValueError(f"{k}: one of {', '.join(CHOICES[k])}")
        out[k] = v
    return out


def effective(book, day: date) -> dict:
    """The policy in force on `day`: defaults, then every policy control active that day."""
    pol = dict(DEFAULTS)
    if book is None:
        return pol
    from datetime import datetime, time

    from coffwe.sim.estate import IST_ZONE

    t = datetime.combine(day, time(0), tzinfo=IST_ZONE)
    for c in sorted(book.active(t, {"policy"}), key=lambda c: c.id):
        pol.update(c.params)
    return pol
