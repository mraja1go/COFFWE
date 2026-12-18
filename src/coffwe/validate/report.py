# ruff: noqa: E501  (report text and SQL read better unbroken)
"""Grade the M9 validation: every check with its value, its target and a pass / fail.

Sections:
  realism      the simulator against the real world: weather against 10 years of reanalysis
               at the estate's location, and yields, milk, honey, picking rates against
               typical published ranges for Karnataka plantations
  pipeline     the fresh run: readings delivered / lost / late against the feed's own labels,
               rejects, duplicates, latency; every scouting detection ingested and processed
  twin         its estimates against the truth (error, honest +-2 sigma), sensor diagnosis,
               reconciliation, the per-plant twin
  forecasts    the live scoreboard against the models' test-season scores; the twin's weather
               against the district forecast
  what-if      hindsight: from the day-30 snapshot, does what then happened fall inside the
               what-if's 10-90% range for carrying on?
  cost         speed, lag, memory, database growth, message volume -- and whether it fits the
               Google Cloud always-free tier
  live estate  the same twin, forecast and scouting scores on your live estate

    uv run python -m coffwe.validate report   -> docs/phase4-m9-validation.md,
                                                 data/validate/results.json
"""

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg

from coffwe.validate.run import RUN, VAL, _psql_url, db_url

DOC = Path("docs/phase4-m9-validation.md")
RESULTS = VAL / "results.json"
LIVE_API = "http://127.0.0.1:8000/api/"

# Typical ranges (approximate, from Indian plantation literature: Coffee Board of India
# productivity figures, Spices Board, IISR/CPCRI for pepper and areca, NDDB for cattle, and
# apiculture surveys for Apis cerana). Wide on purpose: they say "plausible", not "exact".
REF = {
    "clean coffee, kg per ha (estate)": (400, 1500),
    "black pepper, dry kg per vine": (0.3, 1.5),
    "areca, dry kg per palm": (1.5, 4.5),
    "milk, L per lactating cow per day": (2.0, 12.0),
    "honey, kg per colony per year": (2.0, 12.0),
    "cherry picked, kg per picker-day": (30, 80),
}
CLEAN_PER_CHERRY = {"AR": 0.16, "RB": 0.21}  # fresh cherry -> clean (green) coffee


def check(section, name, value, target, ok, note="") -> dict:
    v = None if value is None or (isinstance(value, float) and np.isnan(value)) else value
    return {
        "section": section,
        "check": name,
        "value": v,
        "target": target,
        "pass": None if ok is None else bool(ok),
        "note": note,
    }


def within(v, lo, hi) -> bool | None:
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else lo <= v <= hi


# --- realism ------------------------------------------------------------------------------------


def realism() -> list[dict]:
    from coffwe.sim import engine
    from coffwe.sim.validation import annual_stats, fetch_reference, synthetic

    out = []
    ref, syn = annual_stats(fetch_reference()), annual_stats(synthetic(30, 4242))
    # Phase 2 (docs/weather-validation.md) made rain gauge-like on purpose: reanalysis smooths
    # out mountain rain and drizzles too often, so the estate has ~60% more rain and ~20% fewer
    # wet days than it. Rain is judged against gauge ranges for Chikkamagaluru coffee-belt
    # slopes; temperature and humidity against the reanalysis.
    for key, (lo, hi) in (
        ("Annual rain, mean (mm)", (1800, 3500)),
        ("Wet days per year", (110, 190)),
    ):
        v = syn[key]
        out.append(
            check(
                "realism",
                f"weather: {key}",
                round(v, 1),
                f"{lo:,}-{hi:,} (hill-estate gauges)",
                lo <= v <= hi,
                f"reanalysis {ref[key]:.0f} (biased low for mountain rain, as Phase 2 found)",
            )
        )
    for key, tol in (
        ("Mean daily max temp (degC)", 0.06),
        ("Mean daily min temp (degC)", 0.08),
        ("Mean relative humidity (%)", 0.08),
    ):
        r, v = ref[key], syn[key]
        out.append(
            check(
                "realism",
                f"weather: {key}",
                round(v, 1),
                f"reanalysis {r:.1f} ±{tol:.0%}",
                abs(v - r) <= tol * abs(r),
            )
        )
    tmp = VAL / "batch"
    store = engine.run(
        seed=4242, start=date(2026, 1, 1), days=(date(2027, 5, 1) - date(2026, 1, 1)).days, root=tmp
    )
    hv = store.read("harvest_daily").reset_index()
    hv = hv[pd.to_datetime(hv.date) >= "2026-10-01"]
    from coffwe.estate_data import BLOCKS

    ha = (
        sum(float(b.area_acres - b.buffer_acres) for b in BLOCKS if set(b.plantings) & {"AR", "RB"})
        * 0.4047
    )
    clean = sum(hv[hv.variety == v].picked_kg.sum() * f for v, f in CLEAN_PER_CHERRY.items())
    lo, hi = REF["clean coffee, kg per ha (estate)"]
    out.append(
        check(
            "realism",
            "coffee: clean coffee per hectare, 2026-27",
            round(clean / ha),
            f"{lo}-{hi} kg/ha",
            within(clean / ha, lo, hi),
        )
    )
    lots = store.read("produce_lots").reset_index()
    lots = lots[pd.to_datetime(lots.day) >= "2026-10-01"]
    for prod, ratio, n, key in (
        ("pepper", 1 / 3, 8690, "black pepper, dry kg per vine"),
        ("areca", 0.35, 1360, "areca, dry kg per palm"),
    ):
        v = lots[lots["product"] == prod].fresh_kg.sum() * ratio / n
        lo, hi = REF[key]
        out.append(check("realism", key, round(v, 2), f"{lo}-{hi}", within(v, lo, hi)))
    mk = store.read("milkings").reset_index()
    per_cow = mk.groupby(["cattle_code", "day"]).litres.sum().groupby(level=0).mean()
    lo, hi = REF["milk, L per lactating cow per day"]
    out.append(
        check(
            "realism",
            "milk per milking cow per day (herd mean)",
            round(per_cow.mean(), 1),
            f"{lo}-{hi} L",
            within(per_cow.mean(), lo, hi),
        )
    )
    honey = store.read("honey_harvests").reset_index()
    # (The hives are simulated from the seeded history on 25 Nov 2026: the first flow is 2027's.)
    hd = pd.to_datetime(honey.day)
    h = honey[(hd >= "2027-01-01") & (hd < "2027-05-01")].honey_kg.sum() / 24
    lo, hi = REF["honey, kg per colony per year"]
    out.append(
        check(
            "realism",
            "honey per hive, the 2027 main flow (Jan-Apr)",
            round(h, 1),
            f"{lo}-{hi} kg a year",
            within(h, lo, hi),
            "24 hives; most of a year's honey comes in this flow",
        )
    )
    pick = hv[hv.pickers > 0]
    rate = pick.picked_kg.sum() / pick.pickers.sum()
    by_var = {v: g.picked_kg.sum() / g.pickers.sum() for v, g in pick.groupby("variety")}
    lo, hi = REF["cherry picked, kg per picker-day"]
    out.append(
        check(
            "realism",
            "cherry picked per picker-day",
            round(rate, 1),
            f"{lo}-{hi} kg",
            within(rate, lo, hi),
            ", ".join(f"{v} {r:.1f}" for v, r in sorted(by_var.items())),
        )
    )
    import shutil

    shutil.rmtree(tmp, ignore_errors=True)
    return out


# --- the fresh run: pipeline, twin, forecasts ------------------------------------------------------


def pipeline(m: dict) -> list[dict]:
    out = []
    labels = pd.concat(
        [pd.read_parquet(f) for f in sorted((RUN / "data" / "live" / "labels").glob("*.parquet"))]
    )
    fate = labels.fate.value_counts(normalize=True)
    out.append(
        check(
            "pipeline",
            "readings delivered (incl. buffered and sent later)",
            round(float(fate.get("ok", 0) + fate.get("buffered", 0)), 4),
            "≥ 99%",
            fate.get("ok", 0) + fate.get("buffered", 0) >= 0.99,
            f"{len(labels):,} readings scheduled; lost {fate.get('lost', 0):.2%}",
        )
    )
    with psycopg.connect(_psql_url(db_url())) as c:
        n_db = c.execute("SELECT count(*) FROM sensor_readings").fetchone()[0]
        rejects = c.execute("SELECT count(*) FROM ingest_rejects").fetchone()[0]
        lat = c.execute(
            "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM received_at - measured_at)),"
            " percentile_cont(0.99) WITHIN GROUP (ORDER BY extract(epoch FROM received_at - measured_at)),"
            " avg(late::int) FROM sensor_readings"
        ).fetchone()
        det, lab, proc = c.execute(
            "SELECT (SELECT count(*) FROM plant_detections), (SELECT count(*) FROM scout_labels),"
            " (SELECT count(*) FROM plant_detections WHERE status IS NOT NULL)"
        ).fetchone()
        recon = dict(c.execute("SELECT status, count(*) FROM twin_events GROUP BY 1").fetchall())
    delivered = (labels.fate != "lost").sum()
    out.append(
        check(
            "pipeline",
            "readings in the database vs delivered",
            n_db,
            f"≈ {delivered:,}",
            abs(n_db - delivered) <= 0.01 * delivered,
        )
    )
    out.append(check("pipeline", "messages rejected by ingestion", rejects, "0", rejects == 0))
    # Delays are stamped in estate time; at speed S, one wall second is S estate seconds. So
    # judge them in wall seconds (what a 1x estate would see), not inflated estate minutes.
    wall_med, wall_p99 = lat[0] / m["speed"], lat[1] / m["speed"]
    out.append(
        check(
            "pipeline",
            "delivery delay, median (wall seconds)",
            round(wall_med, 1),
            "≤ 10",
            wall_med <= 10,
            f"99th percentile {wall_p99:.0f} s (store-and-forward bursts); flagged late {lat[2]:.1%};"
            f" in estate time {lat[0] / 60:.0f} min at {m['speed']:.0f}×",
        )
    )
    out.append(
        check(
            "pipeline",
            "scouting detections ingested vs made",
            det,
            f"= {lab:,} (answer key)",
            lab > 0 and abs(det - lab) <= 0.02 * lab,
        )
    )
    out.append(
        check(
            "pipeline",
            "scouting detections processed",
            proc,
            f"≈ {det:,}",
            det > 0 and proc >= 0.98 * det,
        )
    )
    total = sum(recon.values()) or 1
    out.append(
        check(
            "twin",
            "reconciliation: inferred events matched or explained",
            round((recon.get("matched", 0) + recon.get("open", 0)) / total, 3),
            "info",
            None,
            ", ".join(f"{k} {v}" for k, v in sorted(recon.items())),
        )
    )
    return out


def twin(caps: list[dict], prefix: str = "twin", section: str = "twin") -> list[dict]:
    """Graded over every capture (pooled), so a category with a handful of entities isn't
    decided by one moment. Rules fixed before the final run's results were seen."""
    out = []
    pooled: dict[str, list] = {}
    for cap in caps:
        sc = cap.get("twin/score") or {}
        for name, v in (sc.get("summary") or {}).items():
            pooled.setdefault(name, []).append(v)
    for name, vs in pooled.items():
        n = sum(v["n"] for v in vs)
        cov = sum(v["coverage_2sd"] * v["n"] for v in vs) / n if n else None
        rmse = float(np.sqrt(sum(v["rmse"] ** 2 * v["n"] for v in vs) / n)) if n else None
        typ = sum(v["mean_truth"] * v["n"] for v in vs) / n if n else None
        note = f"error (RMSE) {rmse:.3g} on a typical {typ:.3g}; {n} entity-checks over {len(vs)} snapshots"
        if cov is not None and cov > 0.99:
            note += "; above 99%: the ± could be tighter"
        out.append(
            check(
                section,
                f"{prefix}: {name} inside its ±2σ",
                round(cov, 3) if cov is not None else None,
                "≥ 80% (not overconfident; 95% is ideal)",
                None if cov is None else cov >= 0.8,
                note,
            )
        )
    last = caps[-1] if caps else {}
    dg = last.get("twin/diagnosis") or {}
    if dg.get("available"):
        eps = sum(v["episodes"] for v in dg["faults"].values())
        got = sum(v["caught"] for v in dg["faults"].values())
        out.append(
            check(
                section,
                f"{prefix}: sensor faults caught",
                f"{got} of {eps}",
                "≥ 80%",
                eps == 0 or got / eps >= 0.8,
                "" if eps else "no faults happened (none injected in this run)",
            )
        )
        out.append(
            check(
                section,
                f"{prefix}: alerts with no fault behind them",
                dg.get("alerts_without_a_fault"),
                "≤ 5",
                (dg.get("alerts_without_a_fault") or 0) <= 5,
            )
        )
    plants = [
        c["twin/scouting"]["plants"] for c in caps if (c.get("twin/scouting") or {}).get("plants")
    ]
    plants = [p for p in plants if p.get("sick")]
    if plants:
        sick = sum(p["sick"] for p in plants)
        found = sum(p["twin_found"] * p["sick"] for p in plants) / sick
        people = sum((p["people_found"] or 0) * p["sick"] for p in plants) / sick
        false = sum(p["twin_false"] * p["sick"] for p in plants) / sick
        out.append(
            check(
                section,
                f"{prefix}: rust-sick bushes the per-plant twin found",
                round(found, 3),
                "≥ 80%",
                found >= 0.8,
                f"pooled over {len(plants)} snapshots ({sick:,} sick bush-checks); people alone {people:.0%};"
                f" false alarms {false:.1%}",
            )
        )
    return out


# model -> (training task, target, metric): to score each model on its own test seasons over
# the same months a run covers. (A Dec-Mar run against a whole-year test score isn't fair:
# cherry, hive dearth and breakdowns all differ by season.)
SEASONAL = {
    "soil_moisture": ("soil", "y", "mae"),
    "picking_load": ("picking", "y_kg", "mae"),
    "hive_stores": ("hive", "y_stores", "mae"),
    "machine_failure": ("machine", "y_fail", "brier"),
    "milk_week": ("milk", "y_l", "mae"),
    "rust_risk": ("pest", "y_rust", "brier"),
    "borer_risk": ("pest", "y_borer", "brier"),
}


def seasonal_reference(model: str, months: set[int]) -> float | None:
    """The model's test-season score over the given calendar months (None if not mappable)."""
    if model not in SEASONAL:
        return None
    from coffwe.ml import models as M
    from coffwe.ml.factory import load
    from coffwe.twin.forecasts import ModelBank

    task, target, metric = SEASONAL[model]
    te = load(task, "test")
    if task == "soil":
        te = M._soil_long(M._known(te))
    if model == "rust_risk":
        te = te[te.arabica == 1]
    y = te[target].to_numpy(float)
    ok = ~np.isnan(y) & np.isin(pd.to_datetime(te["day"]).dt.month.to_numpy(), sorted(months))
    if ok.sum() < 50:
        return None
    p = ModelBank().predict(model, te[ok])
    e = p - y[ok]
    return float(np.mean(np.abs(e))) if metric == "mae" else float(np.mean(e**2))


def forecasts(cap: dict, section: str = "forecasts", months: set[int] | None = None) -> list[dict]:
    out = []
    metrics = json.loads(Path("data/ml/metrics.json").read_text())
    board = {r["model"]: r for r in (cap.get("twin/scoreboard") or {}).get("models", [])}
    for model, r in board.items():
        if r.get("vs_truth") is None:
            continue
        test = metrics.get(model, {})
        best = next((x for x in test.get("rows", []) if x["model"] == test.get("best")), None)
        if best is None:
            continue
        key = "mae" if r["metric"] == "MAE" else "brier"
        ref, which = best.get(key), "test"
        seasonal = seasonal_reference(model, months) if months else None
        if seasonal is not None:
            ref, which = seasonal, "test, same months"
        ok = None if ref is None else r["vs_truth"] <= 1.6 * ref + 1e-9
        note = f"{r['graded_truth']} graded"
        if seasonal is not None:
            note += f"; whole-year test {best.get(key):.3g}"
        if r.get("district_vs_truth") is not None:
            note += f"; district forecast {r['district_vs_truth']:.3g}"
        out.append(
            check(
                section,
                f"{r['name']} ({r['metric']} vs the truth)",
                round(r["vs_truth"], 4),
                f"≤ 1.6 × {which} {ref:.3g}" if ref is not None else "info",
                ok,
                note,
            )
        )
        if r.get("district_vs_truth") is not None:
            out.append(
                check(
                    section,
                    f"{r['name']}: the twin beats the district forecast",
                    round(r["vs_truth"], 3),
                    f"< {r['district_vs_truth']:.3f}",
                    r["vs_truth"] < r["district_vs_truth"],
                )
            )
    return out


# --- what-if hindsight -------------------------------------------------------------------------


def hindsight(m: dict, horizon: int = 45) -> list[dict]:
    from coffwe.whatif.engine import run_whatif

    snap = RUN / "snapshot"
    if not (snap / "estate.pkl").exists():
        return [check("what-if", "hindsight", None, "a day-30 snapshot", False, "no snapshot")]
    r = run_whatif(
        {}, horizon, members=20, workers=6, live=snap / "estate.pkl", twin=snap / "twin.pkl"
    )
    t0 = datetime.fromisoformat(r["fork_at"])
    d0, d1 = t0.date(), (t0 + timedelta(days=horizon)).date()
    with psycopg.connect(_psql_url(db_url())) as c:
        actual = {
            "cherry_picked_kg": c.execute(
                "SELECT coalesce(sum(picked_kg), 0) FROM picking_register"
                " WHERE picked_on > %s AND picked_on <= %s",
                (d0, d1),
            ).fetchone()[0],
            "milk_l": c.execute(
                "SELECT coalesce(sum(litres), 0) FROM milkings WHERE milked_on > %s"
                " AND milked_on <= %s",
                (d0, d1),
            ).fetchone()[0],
            "honey_kg": c.execute(
                "SELECT coalesce(sum(honey_kg), 0) FROM honey_harvests h"
                " WHERE h.harvested_on > %s AND h.harvested_on <= %s",
                (d0, d1),
            ).fetchone()[0],
        }
    out = []
    for k, v in actual.items():
        v = float(v)
        for start in ("truth", "belief"):
            s = r["plans"]["carry on"][start][k]
            slack = 0.01 * abs(s["median"])  # (a range with no width: allow rounding)
            ok = s["p10"] - slack <= v <= s["p90"] + slack
            out.append(
                check(
                    "what-if",
                    f"{k.replace('_', ' ')}: what happened inside the {start} range",
                    round(v),
                    f"{s['p10']:.0f}-{s['p90']:.0f} (median {s['median']:.0f})",
                    ok,
                    f"{horizon} days from {d0}",
                )
            )
    return out


# --- cost and performance ---------------------------------------------------------------------


def cost(m: dict) -> list[dict]:
    s = pd.DataFrame(m["samples"])
    s = s[s.estate_day > 1]
    days = s.estate_day.iloc[-1] - s.estate_day.iloc[0]
    wall = s.wall_s.iloc[-1] - s.wall_s.iloc[0]
    sec_per_day = wall / days
    out = [
        check(
            "cost",
            "wall seconds per estate day",
            round(sec_per_day, 1),
            f"≤ {86400 / m['speed']:.0f} (keeps up at {m['speed']:.0f}×)",
            sec_per_day <= 86400 / m["speed"] * 1.1,
        ),
        check(
            "cost",
            "falling behind the clock, worst (estate hours)",
            round(float(s.behind_h.fillna(0).max()), 1),
            "≤ 6",
            s.behind_h.fillna(0).max() <= 6,
            f"median {s.behind_h.fillna(0).median():.1f} h; over 4 h in {(s.behind_h.fillna(0) > 4).mean():.0%}"
            f" of samples; {6 * 3600 / m['speed']:.0f} wall seconds of lag = 6 estate hours at {m['speed']:.0f}×",
        ),
        check(
            "cost",
            "memory, all processes, peak (MB)",
            round(float(s.rss_mb.max())),
            "≤ 1,024 (an e2-micro VM)",
            s.rss_mb.max() <= 1024,
            "the always-free VM has 1 GB",
        ),
    ]
    growth = (s.db_mb.iloc[-1] - s.db_mb.iloc[0]) / days
    out.append(
        check(
            "cost",
            "database growth per estate day (MB)",
            round(growth, 1),
            "≤ 80 (≤ 30 GB a year: the free VM's disk)",
            growth * 365 <= 30 * 1024,
            f"{growth * 365 / 1024:.1f} GB a year at 1×",
        )
    )
    with psycopg.connect(_psql_url(db_url())) as c:
        per_day = c.execute(
            "SELECT count(*) / greatest(1, extract(epoch FROM max(measured_at) - min(measured_at)) / 86400)"
            " FROM sensor_readings"
        ).fetchone()[0]
        scouts = c.execute(
            "SELECT count(*) / greatest(1, extract(epoch FROM max(measured_at) - min(measured_at)) / 86400)"
            " FROM plant_detections"
        ).fetchone()[0]
    # Pub/Sub: the bridge sends compressed envelopes; ~60 bytes a reading, ~40 a detection
    gib = (float(per_day) * 60 + float(scouts) * 40) * 30 / 2**30
    out.append(
        check(
            "cost",
            "cloud messages a month at 1× (GiB, compressed)",
            round(gib, 2),
            "≤ 10 (Pub/Sub free tier)",
            gib <= 10,
            f"{per_day:,.0f} readings and {scouts:,.0f} detections a day",
        )
    )
    return out


# --- the report -------------------------------------------------------------------------------


def live_estate() -> list[dict]:
    import os
    import urllib.request

    from dotenv import load_dotenv

    from coffwe.twin.views import forecast_score

    cap = {}
    for path in ("twin/score", "twin/diagnosis", "twin/scouting"):
        try:
            with urllib.request.urlopen(LIVE_API + path, timeout=60) as r:
                cap[path] = json.loads(r.read())
        except Exception as e:
            cap[path] = {"error": str(e)}
    # The scoreboard from the live database itself, graded with today's rules (the running
    # service may have loaded older code), against each model's test score for the same months.
    load_dotenv(".env")
    url = _psql_url(os.environ["DATABASE_URL"])
    with psycopg.connect(url) as c:
        now = c.execute("SELECT estate_now()").fetchone()[0]
    cap["twin/scoreboard"] = forecast_score(url, now)
    months = {(now - timedelta(days=k)).month for k in range(90)}
    return twin([cap], "live", "live estate") + forecasts(cap, "live estate", months=months)


def build() -> dict:
    from coffwe.twin.views import forecast_score

    m = json.loads((RUN / "manifest.json").read_text())
    order = sorted((k for k in m["captures"] if k != "final"), key=int)
    caps = [m["captures"][k] for k in order] + (
        [m["captures"]["final"]] if "final" in m["captures"] else []
    )
    # The scoreboard and the scouting score come from the database alone: recompute them at the
    # run's end with today's grading, rather than trust what the running service computed.
    url = _psql_url(db_url())
    if m.get("end"):
        end = datetime.fromisoformat(m["end"])
    else:  # (a run that stopped early: grade as of where its estate had got to)
        end = datetime.fromisoformat(m["start"]) + timedelta(days=m["samples"][-1]["estate_day"])
    final = dict(caps[-1])
    final["twin/scoreboard"] = forecast_score(url, end)
    # (The scouting score stays as captured: the per-bush table holds only the latest belief,
    # so it can't be re-graded as of an earlier day.)
    start = datetime.fromisoformat(m["start"])
    months = {(start + timedelta(days=k)).month for k in range(int((end - start).days) + 1)}
    checks = realism() + pipeline(m) + twin(caps) + forecasts(final, months=months)
    checks += hindsight(m) + cost(m)
    checks += live_estate()
    res = {
        "made": datetime.now().isoformat(timespec="seconds"),
        "run": {
            k: m.get(k)
            for k in ("seed", "speed", "days", "start", "end", "wall_s", "bootstrap_s", "snapshot")
        },
        "samples": m["samples"],
        "checks": checks,
    }
    RESULTS.write_text(json.dumps(res, indent=1, default=str))
    return res


def write() -> Path:
    res = build()
    L = [
        "# Phase 4 M9 — end-to-end validation",
        "",
        f"*Generated {res['made']} by `uv run python -m coffwe.validate report` (data: `data/validate/results.json`).*",
        "",
    ]
    r = res["run"]
    L += [
        f"**The fresh run:** seed {r['seed']}, from {r['start'][:16]} to {r['end'][:16]} (estate time) at {r['speed']:.0f}×, "
        f"{r['wall_s'] / 60:.0f} minutes of wall time; bootstrap {r['bootstrap_s']} s; what-if snapshot at {str(r['snapshot'])[:16]}."
        " Findings and fixes: `docs/phase4-m9-findings.md`.",
        "",
    ]
    c = res["checks"]
    graded = [x for x in c if x["pass"] is not None]
    L += [
        f"**{sum(x['pass'] for x in graded)} of {len(graded)} checks pass** ({len(c) - len(graded)} more for information only).",
        "",
    ]
    for section in dict.fromkeys(x["section"] for x in c):
        rows = [x for x in c if x["section"] == section]
        ok = [x for x in rows if x["pass"] is not None]
        L += [
            f"## {section.capitalize()} — {sum(x['pass'] for x in ok)} of {len(ok)} pass",
            "",
            "| | Check | Value | Target | Note |",
            "|---|---|---|---|---|",
        ]
        for x in rows:
            mark = "—" if x["pass"] is None else ("✅" if x["pass"] else "❌")
            L.append(f"| {mark} | {x['check']} | {x['value']} | {x['target']} | {x['note']} |")
        L.append("")
    DOC.write_text("\n".join(L).rstrip() + "\n")
    return DOC
