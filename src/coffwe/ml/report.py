"""The M6 model report: what each model learned, how it scores against its baselines on
seeds it never saw, which inputs matter, and where it falls short.

    uv run python -m coffwe.ml report   -> docs/phase4-m6a-report.md
"""

import json
from pathlib import Path

from coffwe.ml import factory
from coffwe.ml.models import OUT

DOC = Path("docs/phase4-m6a-report.md")

FINDINGS = """## What we found (in plain words)

- **Every model beat every baseline on seasons it never saw.** The step that mattered most was
  usually from linear to trees (forest or boosting): farm behaviour is full of thresholds and
  interactions (rust needs warm *and* wet; soil water stops falling at the wilting point) that
  a straight line can't draw. Forest and boosting were close everywhere; boosting won more often.
- **Weather.** The district forecast, taken as issued, is worse than simply assuming an ordinary
  day for this month: its temperatures are ~2 degC too warm for the hillside and its rain amounts
  are wild a week out. Corrected with the estate's own mast, it becomes the best forecast we have
  -- day-1 maximum temperature to well under 1 degC, and a chance of rain 33% better (Brier). The
  correction's skill fades with lead time, as all forecasts' does.
- **Soil water a week ahead** is 43% better than "it'll stay as it is", with the error at 7 days
  (~0.011 m3/m3) close to persistence's error at 2 days. It leans on the twin's estimate (M4) and
  the forecast rain: the ML stands on the twin's shoulders, and the raw probe is far worse.
- **Pests.** "Will rust cross 15% within four weeks?" ranks risky blocks almost perfectly
  (AUC 0.98) where M5's rust-weather rule says yes too often (precision 0.30); the borer is
  harder (AUC ~0.9) -- it hides inside berries, and scouting catches it late.
- **Yield.** By October the model's estate total is within ~4% of the harvest, against ~16% for
  the crop count read as kg per bush. In June, before any count, ~5%. How the estate is run
  matters as much as the bushes: no pest management costs a large share of the crop.
- **Faults.** On spikes the learned detector and M5's rules are equal (both ~2,050 of 2,054, no
  false alarms). On stuck sensors the learned one is faster (median 1 h vs 1.75 h) and catches
  two more, but raises ~10x the false alarms. **M5's rules stay in charge**; the learned detector
  is a second opinion, not a replacement -- a hand-written rule built on the physics of the
  sensor is hard to beat.

**Two things went wrong on the way, both worth remembering:**
- *The simulator hired pickers for the first season only.* Long runs showed 80% of the crop
  falling to the ground from the second season. Every earlier run was one season long, so no
  test could see it. Fixed: the picking season recurs every year.
- *The forecast leaked the truth.* The first version made forecast humidity and temperature
  from the true weather plus noise, so a model could read the real rain from them even when the
  forecast's rain was wrong: suspiciously good scores (Brier 0.020 tomorrow). Real forecasts are
  wrong *consistently*; now ours are too. **When a model looks too good, look for a leak.**
"""

INTRO = {
    "weather": "Correcting the regional forecast with the estate's own mast (Model Output "
    "Statistics). The district forecast is for lower, warmer ground and misses some of the "
    "hill's rain; its errors grow with lead time.",
    "soil": "The true root-zone soil water 1-7 days ahead, per block, from tonight's twin "
    "estimate, the weather so far and the regional forecast. Models predict the *change* "
    "from the twin's estimate.",
    "pest": "Will leaf rust (15% of leaves) or the berry borer (5% of berries) cross its spray "
    "threshold in the next four weeks? Asked every Monday per block and variety, from what the "
    "estate knows: warm leaf-wet hours at the field station, rain, the last fortnight's "
    "scouting and trap catches, and the last sprays.",
    "yield": "The season's harvest per plant, per block and variety: forecast on 1 June (after "
    "the blossom) and on 16 October (with the crop count).",
    "fault": "Is this reading from a stuck sensor, or a spike? Every reading of the soil "
    "probes, thermometers, humidity and sun sensors for a year, labelled by the simulator.",
}
UNITS = {
    "soil_moisture": "m3/m3",
    "weather_tmax": "degC",
    "weather_tmin": "degC",
    "weather_rain_mm": "mm",
    "yield_jun": "kg cherry per plant",
    "yield_oct": "kg cherry per plant",
}


def _f(x, nd=3):
    if x is None:
        return "-"
    if isinstance(x, float):
        return f"{x:.2e}" if 0 < abs(x) < 10**-nd else f"{x:.{nd}f}"
    return str(x)


def _ladder_table(r: dict) -> list[str]:
    reg = r["kind"] == "reg"
    if reg:
        head = "| | model | RMSE | MAE | skill vs best baseline |\n|---|---|---|---|---|"
    else:
        head = (
            "| | model | Brier | AUC | precision @0.5 | recall @0.5 | skill vs best baseline |\n"
            "|---|---|---|---|---|---|---|"
        )
    out = [head]
    for x in r["rows"]:
        star = (
            "**best**"
            if x["model"] == r["best"]
            else ("baseline" if x["kind"] == "baseline" else "")
        )
        sk = f"{x['skill']:+.0%}" if x.get("skill") is not None else "-"
        if reg:
            out.append(f"| {star} | {x['model']} | {_f(x['rmse'])} | {_f(x['mae'])} | {sk} |")
        else:
            out.append(
                f"| {star} | {x['model']} | {_f(x['brier'])} | {_f(x['auc'], 2)} | "
                f"{_f(x['precision'], 2)} | {_f(x['recall'], 2)} | {sk} |"
            )
    return out


def write() -> Path:
    m = json.loads((OUT / "metrics.json").read_text())
    n = len(list((factory.ROOT / "soil").glob("seed*.parquet")))
    L = [
        "# Phase 4 M6a — classical ML: the model report",
        "",
        "*Generated by `uv run python -m coffwe.ml report` from `data/ml/metrics.json`.*",
        "",
        "## How these were made",
        "",
        f"- **{n} simulated seasons** (seeds {factory.FIRST_SEED}..{factory.FIRST_SEED + n - 1}), "
        "each run from January 2026 to May 2029: the estate's records start in late 2026, so "
        "every seed gives two full seasons (2027, 2028). The seeds run the estate differently: "
        + ", ".join(sorted({v for v, _ in factory.VARIANTS}))
        + ".",
        f"- **Trained on {n - factory.N_TEST}, tested on {factory.N_TEST} seeds no model ever "
        f"saw** ({', '.join(map(str, factory.test_seeds(n)))}): different weather years, pests, "
        "breakdowns. A model that memorised its training seasons would fail here.",
        "- **Features are only what the estate knows** (sensor readings with all their faults, "
        "the twin's soil-water estimate, records, the regional forecast, how the estate is run); "
        "**targets are the truth**.",
        "- **A ladder per prediction:** baselines (no ML), then a linear model, a random forest "
        "and gradient boosting. *Skill* = how much better than the best baseline (positive is "
        "better; RMSE for amounts, the Brier score for probabilities).",
        "",
        "Scores: **RMSE** (typical error, big misses count more), **MAE** (average error), "
        "**Brier** (mean squared error of a probability: 0 is perfect, lower is better), **AUC** "
        "(how well it ranks risky above safe: 0.5 is a coin toss, 1 perfect), precision and "
        "recall when the probability is read as yes at 0.5.",
        "",
        FINDINGS,
    ]
    order = ["weather", "soil", "pest", "yield", "fault"]
    for task in order:
        rs = [r for r in m.values() if r.get("task") == task]
        if not rs:
            continue
        L += [f"## {task.capitalize()}", "", INTRO[task], ""]
        for r in rs:
            unit = UNITS.get(r["name"], "probability")
            L += [f"### {r['name']} ({r['target']}, {unit})", ""]
            L += [f"{r['n_train']:,} training rows, {r['n_test']:,} test rows.", ""]
            L += _ladder_table(r)
            L.append("")
            if "by_lead" in r:
                a, b = ("persistence", "model") if task == "soil" else ("raw", "model")
                lab = "persistence" if task == "soil" else "forecast as issued"
                met = "RMSE" if r["kind"] == "reg" else "Brier"
                L += [f"By lead time ({met}): days ahead -> {lab} / best model", ""]
                L.append(
                    "| lead (days) | "
                    + " | ".join(str(x["lead"]) for x in r["by_lead"])
                    + " |\n|---|"
                    + "---|" * len(r["by_lead"])
                )
                L.append(f"| {lab} | " + " | ".join(_f(x[a]) for x in r["by_lead"]) + " |")
                L.append(f"| {r['best']} | " + " | ".join(_f(x[b]) for x in r["by_lead"]) + " |")
                L.append("")
            if "estate_total_error_pct" in r:
                e = r["estate_total_error_pct"]
                L += [
                    "Error in the **estate's season total** (mean over test seasons): "
                    + "; ".join(f"{k} {v:.1f}%" for k, v in e.items()),
                    "",
                ]
            if "episodes" in r:
                L += ["Fault **episodes** on the test seeds, learned detector vs M5's rules:", ""]
                L.append("| | episodes | caught | median delay (h) | alarms | false alarms |")
                L.append("|---|---|---|---|---|---|")
                for who, g in r["episodes"].items():
                    L.append(
                        f"| {who} | {g['episodes']} | {g['caught']} | {_f(g['median_delay_h'], 1)}"
                        f" | {g['alarms']} | {g['false_alarms']} |"
                    )
                L.append("")
            imp = ", ".join(f"{k} ({v:.3g})" for k, v in r["importance"][:6])
            L += [f"What the {r['best']} model leans on (permutation importance): {imp}.", ""]
    DOC.write_text("\n".join(L).rstrip() + "\n")
    return DOC
