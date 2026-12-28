# ruff: noqa: E501
"""Phase 6 M2: the machine-breakdown model -- the chance a machine breaks down within 30 days.

Phase 5 found the Phase 4 forecast too weak to service by (2.5x the usual rate at 5% risk, none
above 10%). This one is built from the machine log alone -- the meter since the last service,
recent use, services and failures -- and from each machine type's wear-out life *learned from
the training seasons' breakdowns* (a Weibull fit with censoring: a service or the season's end
stops a life before it fails). Never the simulator's wear percentage, which is computed from each
machine's true life.

Judged on the validation seeds against the Phase 4 forecast and the learned wear-out risk alone:
  ranking     AUC (how well it orders machine-days by risk), Brier score
  servicing   if every machine-day at or above a risk level were serviced: how many of them
              would have broken down within 30 days (precision), and what share of the
              breakdowns would have been flagged first (recall)

    uv run python -m coffwe.learn machines
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "learn" / "machine.parquet"
MODELS = ROOT / "data" / "learn" / "models"
FEATURES = [
    "usage",
    "usage_30d",
    "days_since_service",
    "days_since_failure",
    "failures_365d",
    "month",
    "kind_id",
    "weibull_30d",
]


def lives(df: pd.DataFrame) -> pd.DataFrame:
    """Each machine's lives between resets: (kind, meter at the end, failed?). A failure ends a
    life with the meter as it stood the day before; a service or the season's end censors it."""
    out = []
    for (_s, _a, asset), g in df.sort_values("day").groupby(["seed", "arm", "asset"]):
        u, f = g.usage.to_numpy(), g.fail_30d.to_numpy()
        kind = asset.split("-")[0]
        days = g.day.to_numpy()
        start = 0
        for i in range(1, len(u)):
            reset = u[i] < u[i - 1] - 1e-9 or (days[i] - days[i - 1]) > np.timedelta64(1, "D")
            if reset:  # (a gap = the machine was out of action: it failed or went for service)
                failed = f[i - 1] == 1 and (days[i] - days[i - 1]) > np.timedelta64(1, "D")
                out.append((kind, u[i - 1], failed))
                start = i
        if start < len(u):
            out.append((kind, u[-1], False))
    return pd.DataFrame(out, columns=["kind", "life", "failed"])


def fit_weibull(life: np.ndarray, failed: np.ndarray) -> tuple[float, float]:
    """Shape k and scale eta by maximum likelihood, failures and censored lives together."""
    from scipy.optimize import minimize

    life = np.maximum(life, 1e-6)

    def nll(p):
        k, eta = np.exp(p)
        z = (life / eta) ** k
        return -(np.sum(failed * (np.log(k / eta) + (k - 1) * np.log(life / eta))) - np.sum(z))

    best = minimize(nll, x0=[np.log(1.5), np.log(np.median(life) * 3 + 1)], method="Nelder-Mead")
    k, eta = np.exp(best.x)
    return float(k), float(eta)


def weibull_30d(usage, usage_30d, k, eta):
    """Chance of failing during the next 30 days' use (taken as the last 30 days'), having
    survived this far: 1 - exp(H(u) - H(u + du))."""
    h0, h1 = (usage / eta) ** k, ((usage + usage_30d) / eta) ** k
    return 1 - np.exp(h0 - h1)


def train_and_judge() -> dict:
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import brier_score_loss, roc_auc_score

    df = pd.read_parquet(DATA)
    from coffwe.learn.features import cap

    lv = lives(df[df.split == "train"])  # (lives from the raw log, before the caps)
    tr, va = cap(df[df.split == "train"]), cap(df[df.split == "validation"])  # (as when deciding)
    params = {}
    for kind, g in lv.groupby("kind"):
        if g.failed.sum() >= 3:  # (enough breakdowns to learn a life from)
            params[kind] = fit_weibull(g.life.to_numpy(), g.failed.to_numpy().astype(float))
    kinds = sorted(df.kind.unique())
    for d in (tr, va):
        d["kind_id"] = d.kind.map({k: i for i, k in enumerate(kinds)})
        d["weibull_30d"] = [
            weibull_30d(u, du, *params[k]) if k in params else 0.0
            for u, du, k in zip(d.usage, d.usage_30d, d.kind, strict=True)
        ]
    clf = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=31,
        categorical_features=[FEATURES.index("kind_id")],
        random_state=0,
    )
    clf.fit(tr[FEATURES], tr.fail_30d)
    p = clf.predict_proba(va[FEATURES])[:, 1]
    y = va.fail_30d.to_numpy()
    cand = {
        "new model": p,
        "learned wear-out risk alone": va.weibull_30d.to_numpy(),
        "Phase 4 forecast": va.m6.fillna(0).to_numpy(),
    }

    def servicing(score):
        out = {}
        for t in (0.05, 0.10, 0.20, 0.30):
            f = score >= t
            out[f"risk >= {t:.0%}"] = {
                "flags_share_of_days": round(float(f.mean()), 4),
                "precision": round(float(y[f].mean()), 3) if f.any() else None,
                "recall": round(float(f[y == 1].mean()), 3),
            }
        return out

    report = {
        "rows": {
            "train": len(tr),
            "validation": len(va),
            "validation_positive_days": int(y.sum()),
            "base_rate": round(float(y.mean()), 4),
        },
        "learned_lives": {
            k: {
                "k": round(v[0], 2),
                "eta": round(v[1], 1),
                "lives": int((lv.kind == k).sum()),
                "failures": int(lv[lv.kind == k].failed.sum()),
            }
            for k, v in params.items()
        },
        "ranking": {
            name: {
                "auc": round(float(roc_auc_score(y, s)), 3),
                "brier": round(float(brier_score_loss(y, np.clip(s, 0, 1))), 5),
            }
            for name, s in cand.items()
        },
        "servicing": {name: servicing(s) for name, s in cand.items()},
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"features": FEATURES, "model": clf, "kinds": kinds, "weibull": params},
        MODELS / "machine_breakdown.joblib",
    )
    (MODELS / "machine_breakdown.json").write_text(json.dumps(report, indent=1))
    return report
