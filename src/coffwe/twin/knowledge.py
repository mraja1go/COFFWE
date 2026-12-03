"""The estate's agronomy and fertilizer knowledge base.

What a seasoned Western Ghats coffee manager knows, written down: for each problem, the
signs, why it matters, and what to do -- with doses and timing from standard Indian
shaded-coffee practice (Coffee Board of India guidance and common estate practice,
simplified for this imaginary estate; the estate is organic-leaning, so organic and
low-input options come first).

An action with an `order` can be carried out from the twin with one click: the advisor
fills in the block (or hive, machine) and sends it to the estate as one of your orders.
This file is data, not code paths: the advisor (advisor.py) decides *when* each entry
applies; this says *what to do* about it. Phase 5's rule-based brains grow from here.
"""

KB: dict[str, dict] = {
    "leaf_rust": {
        "problem": "Coffee leaf rust (Hemileia vastatrix)",
        "signs": "Orange powdery spots under the leaves; yellow patches on top; leaves dropping.",
        "why": "Lost leaves can't fill this year's berries or carry next year's crop; "
        "Arabica is highly susceptible, Robusta largely resistant.",
        "actions": [
            {
                "do": "Spray 1% Bordeaux mixture (1 kg copper sulphate + 1 kg lime in 100 L "
                "water, ~2 kg each per acre), covering the undersides of the leaves.",
                "order": {"action": "spray", "product": "bordeaux"},
                "when": "In a dry break, before the next wet spell; repeat after ~30 days while "
                "wet weather lasts. Not on a rainy day: it washes off.",
            },
            {
                "do": "Top-dress potash (muriate of potash ~80 kg/ha): potassium-starved bushes "
                "rust more and recover slower.",
                "order": {"action": "fertilize", "product": "MOP", "kg_per_ha": 80},
                "when": "With the next soil moisture (after rain).",
            },
            {
                "do": "Thin the overhead shade where it is dense, so leaves dry faster after rain.",
                "order": None,
                "when": "Before the monsoon (Feb-Apr lopping).",
            },
        ],
    },
    "berry_borer": {
        "problem": "Coffee berry borer (Hypothenemus hampei)",
        "signs": "Pin holes at the tip of green and ripe berries; powdery frass; berries dropping.",
        "why": "Bored beans lose weight and quality; the pest breeds in berries left on the "
        "bush or fallen on the ground and carries over to the next crop.",
        "actions": [
            {
                "do": "Spray Beauveria bassiana (a fungus that kills the beetles), ~0.4 kg/acre.",
                "order": {"action": "spray", "product": "beauveria"},
                "when": "Evening, humid weather; repeat after 3 weeks if counts stay high.",
            },
            {
                "do": "Pick ripe and over-ripe cherry promptly -- send a crew to the block.",
                "order": {"action": "pick", "pickers": 10},
                "when": "Next picking day.",
            },
            {
                "do": "After the harvest, glean every fallen and left-over berry (destroy them).",
                "order": None,
                "when": "Feb-May, once picking is over (the gleaning policy).",
            },
        ],
    },
    "stem_borer": {
        "problem": "White stem borer (Xylotrechus quadripes)",
        "signs": "Yellowing, wilting Arabica bushes; ridges and bore holes on the stem; sawdust.",
        "why": "Larvae tunnel inside the stem; the bush dies within the year, and adults "
        "spread to sunny neighbours in the April-May and October-December flights.",
        "actions": [
            {
                "do": "Uproot and burn every infested bush (keep the uprooting policy on).",
                "order": None,
                "when": "As soon as found; trace the whole block in the flight seasons.",
            },
            {
                "do": "Keep two-tier shade over Arabica: the beetles favour sunny bushes.",
                "order": None,
                "when": "Plan shade planting for the monsoon.",
            },
            {
                "do": "Replant the gaps with healthy saplings.",
                "order": {"action": "replant"},
                "when": "June-July planting window.",
            },
        ],
    },
    "quick_wilt": {
        "problem": "Pepper quick wilt (Phytophthora capsici foot rot)",
        "signs": "Pepper vine wilting suddenly, leaves yellow and falling, dark rot at the collar.",
        "why": "Soil-borne: spreads to neighbouring vines in waterlogged monsoon soil and kills.",
        "actions": [
            {
                "do": "Pull out and burn the dead and dying vines (the removal policy).",
                "order": None,
                "when": "At once.",
            },
            {
                "do": "Drench the soil around neighbouring vines with 1% Bordeaux mixture "
                "(5-10 L per vine) and apply Trichoderma-enriched compost.",
                "order": {"action": "spray", "product": "bordeaux"},
                "when": "At the onset of the monsoon and again in August.",
            },
            {
                "do": "Improve drainage around the supports so water doesn't stand.",
                "order": None,
                "when": "Before the monsoon.",
            },
        ],
    },
    "koleroga": {
        "problem": "Areca koleroga / fruit rot (Phytophthora meadii)",
        "signs": "Water-soaked patches on young nuts, nuts dropping, white mycelium on bunches.",
        "why": "Heavy monsoon rain spreads it bunch to bunch; nut losses can be large.",
        "actions": [
            {
                "do": "Spray 1% Bordeaux mixture on the bunches.",
                "order": {"action": "spray", "product": "bordeaux"},
                "when": "Before the monsoon, then in breaks between rains (every 40-45 days).",
            },
            {
                "do": "Collect and destroy fallen nuts.",
                "order": None,
                "when": "Through the monsoon.",
            },
        ],
    },
    "drought_stress": {
        "problem": "Soil water stress",
        "signs": "Soil moisture sensors low; leaves wilting by midday; flowers or young berries dropping.",
        "why": "Dry soil at blossom time costs the year's crop; long stress weakens and kills bushes.",
        "actions": [
            {
                "do": "Irrigate the block (~25 mm by sprinkler or drip), within what the reservoir can spare.",
                "order": {"action": "irrigate", "mm": 25},
                "when": "Early morning, next day.",
            },
            {
                "do": "Turn on the dry-season irrigation policy so stressed blocks are watered automatically.",
                "order": None,
                "when": "For the rest of the dry season.",
            },
            {
                "do": "Mulch the basins with pruned leaves and husk to keep the moisture in.",
                "order": None,
                "when": "Now.",
            },
        ],
    },
    "low_nitrogen": {
        "problem": "Low soil nitrogen",
        "signs": "Soil test N below ~80 kg/ha; pale, yellowish young leaves; poor new growth.",
        "why": "Nitrogen drives leaf and wood growth, and so next year's crop.",
        "actions": [
            {
                "do": "Apply neem cake, ~250 kg/ha (slow-release nitrogen, also suppresses nematodes).",
                "order": {"action": "fertilize", "product": "NEEM-CAKE", "kg_per_ha": 250},
                "when": "With soil moisture: pre-monsoon (May) or post-monsoon (Sep-Oct).",
            },
            {
                "do": "Or vermicompost, 2-3 t/ha, worked into the basins.",
                "order": {"action": "fertilize", "product": "VERMICOMPOST", "kg_per_ha": 2500},
                "when": "Post-harvest or post-monsoon.",
            },
        ],
    },
    "low_phosphorus": {
        "problem": "Low soil phosphorus",
        "signs": "Soil test P below ~15 kg/ha; weak roots and poor flowering.",
        "why": "Phosphorus builds roots and flowers; acid laterite soils lock it up.",
        "actions": [
            {
                "do": "Apply rock phosphate, ~200 kg/ha (slow release, suits acid soils).",
                "order": {"action": "fertilize", "product": "ROCK-PHOS", "kg_per_ha": 200},
                "when": "Pre-monsoon (May).",
            },
        ],
    },
    "low_potassium": {
        "problem": "Low soil potassium",
        "signs": "Soil test K below ~100 kg/ha; leaf edges scorched; light, poorly filled beans.",
        "why": "Potassium fills the beans and toughens leaves against rust and drought.",
        "actions": [
            {
                "do": "Apply muriate of potash, ~100 kg/ha.",
                "order": {"action": "fertilize", "product": "MOP", "kg_per_ha": 100},
                "when": "Split: pre-monsoon (May) and post-monsoon (Sep).",
            },
        ],
    },
    "acid_soil": {
        "problem": "Acid soil",
        "signs": "Soil test pH below 5.0.",
        "why": "Below pH 5 phosphorus is locked up and roots are damaged by aluminium.",
        "actions": [
            {
                "do": "Apply dolomite lime, ~1 t/ha (also supplies calcium and magnesium).",
                "order": {"action": "fertilize", "product": "DOLOMITE", "kg_per_ha": 1000},
                "when": "Pre-monsoon (Mar-Apr), at least 2-3 weeks apart from other fertilizers.",
            },
        ],
    },
    "soil_test_due": {
        "problem": "No recent soil test",
        "signs": "No soil test of this block in the last 12 months.",
        "why": "Fertilizer without a soil test is guesswork.",
        "actions": [
            {
                "do": "Send soil samples from the block to the estate lab.",
                "order": {"action": "soil_test"},
                "when": "Before the next fertilizer round.",
            },
        ],
    },
    "machine_down": {
        "problem": "Machine out of action",
        "signs": "The maintenance log shows it faulty or in service.",
        "why": "A broken pulper delays processing; a broken pump stops irrigation.",
        "actions": [
            {
                "do": "Get it repaired (expedite the repair).",
                "order": {"action": "service"},
                "when": "Now.",
            },
        ],
    },
    "weak_colony": {
        "problem": "Weak or hungry bee colony",
        "signs": "Few frames of bees or low honey stores at the beekeeper's inspection.",
        "why": "A starving colony dwindles or absconds, especially in the monsoon dearth.",
        "actions": [
            {
                "do": "Feed sugar syrup (~0.5-1 kg sugar).",
                "order": {"action": "hive", "do": "feed", "kg": 1.0},
                "when": "Evening, now.",
            },
            {
                "do": "Turn on the sugar-feeding policy for the dearth season.",
                "order": None,
                "when": "June-September.",
            },
        ],
    },
}

# The fertilizer side of the knowledge base: what each product is and how it's used.
FERTILIZERS: dict[str, str] = {
    "VERMICOMPOST": "Vermicompost (estate-made): ~1.5% N, 0.8% P2O5, 1% K2O; 2-3 t/ha after "
    "harvest; builds soil organic matter.",
    "BIOSLURRY": "Biogas slurry (estate-made): dilute N and K; fertigation of the blocks beside the core.",
    "NEEM-CAKE": "Neem cake: ~5% N, slow release, suppresses nematodes; 200-300 kg/ha.",
    "ROCK-PHOS": "Rock phosphate: ~20% P2O5, slow release, best on acid soils; 150-200 kg/ha pre-monsoon.",
    "MOP": "Muriate of potash: 60% K2O; 80-120 kg/ha a year in two splits.",
    "DOLOMITE": "Dolomite lime: raises pH, adds Ca and Mg; ~1 t/ha every 2 years when pH < 5.5.",
    "NPK-LEGACY": "NPK 17:17:17 (being phased out on this estate): fast-release; 150 kg/ha.",
}
