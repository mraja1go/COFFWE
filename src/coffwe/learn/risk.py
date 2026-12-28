# ruff: noqa: E501
"""Phase 6 M2: pest risk -- the chance a unit now below the spray threshold crosses it within
28 days (berry borer 5% of berries bored, any unit; leaf rust 8% of leaves, Arabica).

Phase 4's models learned from people's scouting only. These also see the scouting machines:
the borer risk uses the nowcast's inputs (people and rover, of every age, traps, sprays, crop,
weather); the rust risk uses each source's rust grades (people, rover, drone) over 1, 2 and 4
weeks, Bordeaux, rain and temperature.

Judged on the validation seeds, on the unit-days below the threshold (the question both models
answer), against the Phase 4 forecasts: AUC and Brier score, and at 50% (where the Pest brain
acts on the borer, and calls it infection weather for rust): crossings caught, false alarms.

    uv run python -m coffwe.learn risk
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
LEARN = ROOT / "data" / "learn"
MODELS = LEARN / "models"
RUST_FEATURES = [
    f"{s}_{k}_{w}d"
    for s in ("person", "rover", "drone")
    for k in ("n", "rusty")
    for w in (7, 14, 28)
] + ["days_since_bordeaux", "rain_14d", "rain_28d", "wet_days_14d", "tmean_14d", "doy"]


def _judge(y, scores: dict) -> dict:
    from sklearn.metrics import brier_score_loss, roc_auc_score

    out = {}
    for name, s in scores.items():
        s = np.clip(np.nan_to_num(s, nan=0.0), 0, 1)
        f = s >= 0.5
        out[name] = {
            "auc": round(float(roc_auc_score(y, s)), 3),
            "brier": round(float(brier_score_loss(y, s)), 4),
            "crossings_caught_at_50pct": round(float(f[y == 1].mean()), 3),
            "false_alarms_at_50pct": round(float(f[y == 0].mean()), 3),
        }
    return out


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier

    from coffwe.learn.nowcast import FEATURES as BORER_FEATURES
    from coffwe.learn.nowcast import _x

    rust = pd.read_parquet(LEARN / "rust.parquet")
    borer = pd.read_parquet(LEARN / "borer.parquet")
    report = {}
    # borer: the nowcast's inputs, labelled from the next 28 days
    b = borer.merge(
        rust[["seed", "arm", "day", "unit", "borer_max_28d", "m6_borer"]],
        on=["seed", "arm", "day", "unit"],
        how="inner",
    )
    b = b[(b.truth < 0.05) & b.borer_max_28d.notna()]
    b["y"] = (b.borer_max_28d >= 0.05).astype(int)
    tr, va = b[b.split == "train"], b[b.split == "validation"]
    cb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        _x(tr), tr.y
    )
    pb = cb.predict_proba(_x(va))[:, 1]
    report["borer"] = {
        "rows": {"train": len(tr), "validation": len(va), "crossings": int(va.y.sum())},
        "judged": _judge(
            va.y.to_numpy(), {"new model": pb, "Phase 4 forecast": va.m6_borer.to_numpy(float)}
        ),
    }
    # rust: Arabica, every source's grades
    r = rust[(rust.variety == "AR") & (rust.rust_now < 0.08) & rust.rust_max_28d.notna()].copy()
    r["y"] = (r.rust_max_28d >= 0.08).astype(int)
    r["split"] = np.where(r.seed >= 2030, "validation", "train")
    from coffwe.learn.features import cap

    tr, va = cap(r[r.split == "train"]), cap(r[r.split == "validation"])  # (as when deciding)
    cr = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        tr[RUST_FEATURES].astype(float), tr.y
    )
    pr = cr.predict_proba(va[RUST_FEATURES].astype(float))[:, 1]
    people_only = [f for f in RUST_FEATURES if not f.startswith(("rover", "drone"))]
    cp = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
        tr[people_only].astype(float), tr.y
    )
    pp = cp.predict_proba(va[people_only].astype(float))[:, 1]
    report["rust"] = {
        "rows": {"train": len(tr), "validation": len(va), "crossings": int(va.y.sum())},
        "judged": _judge(
            va.y.to_numpy(),
            {
                "new model": pr,
                "new model, people's scouting only": pp,
                "Phase 4 forecast": va.m6_rust.to_numpy(float),
            },
        ),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "borer": {"features": BORER_FEATURES, "model": cb},
            "rust": {"features": RUST_FEATURES, "model": cr},
        },
        MODELS / "pest_risk.joblib",
    )
    (MODELS / "pest_risk.json").write_text(json.dumps(report, indent=1))
    return report
