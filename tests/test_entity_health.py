"""Phase 4 M2: entity-level state and health -- individual plants (truth and scouting),
workers' days, and the daily status of animals, hives and machines; the twin's views."""

from datetime import date, timedelta

import numpy as np
import psycopg
import pytest
from scipy.spatial import cKDTree

from coffwe.estate_data import worker_specs
from coffwe.feed.ingest import psycopg_url
from coffwe.sim.plants import PLANTING_WINDOW, RUST_CLASS_EDGES
from coffwe.twin.health import entity_health, health_payload


@pytest.fixture(scope="module")
def store(db_run):
    return db_run


@pytest.fixture(scope="module")
def weekly(store):
    return store.read("plant_weekly")


@pytest.fixture(scope="module")
def url(db_run):
    from tests.conftest import _test_db_url

    return psycopg_url(_test_db_url())


def unit_of(tags):
    return tags.str.rsplit("-", n=1).str[0]  # "B8-AR-00100" -> "B8-AR"


def test_plants_add_up_to_their_block(store, weekly):
    """The block model stays the authority: plant means/sums equal the block's numbers."""
    pest = store.read("pest_daily")
    coffee = store.read("coffee_daily")
    days = sorted(weekly.index.unique())
    for day in days[10::12]:
        snap = weekly.loc[day]
        snap = snap[snap["tag"].str.contains("-AR-|-RB-")]
        alive = snap[snap["status"] != "dead"]
        by_unit = alive.groupby(unit_of(alive["tag"]))
        p = pest.loc[day].set_index(pest.loc[day].block_code + "-" + pest.loc[day].variety)
        rust = by_unit["rust"].mean()
        assert np.allclose(rust, p.loc[rust.index, "rust_incidence"], atol=2e-3)
        c = coffee.loc[day]
        unit = c.block_code + "-" + c.variety
        crop = (c.green_kg + c.ripe_kg + c.overripe_kg).groupby(unit).sum()
        cherries = by_unit["cherry_kg"].sum()
        assert np.allclose(cherries, crop.loc[cherries.index], rtol=1e-3, atol=0.5)


def test_rust_comes_in_patches(weekly):
    """Rust spreads from infected bushes to their neighbours: a bush's rust is correlated
    with its neighbours', far beyond what scattering the same rust at random would give."""
    from coffwe.twin.placement import place_block

    peak = weekly[weekly["tag"].str.startswith("B8-AR-")].groupby(level=0)["rust"].mean().idxmax()
    snap = weekly.loc[peak]
    snap = snap[snap["tag"].str.startswith("B8-AR-")].set_index("tag")
    pos = {e.code: (e.x, e.y) for e in place_block("B8") if e.code in snap.index}
    tags = list(pos)
    xy = np.array([pos[t] for t in tags])
    rust = snap.loc[tags, "rust"].to_numpy()
    neighbours = cKDTree(xy).query_ball_point(xy, r=5.0)
    near = np.array([rust[[j for j in n if j != i]].mean() for i, n in enumerate(neighbours)])
    corr = np.corrcoef(rust, near)[0, 1]
    shuffled = np.random.default_rng(0).permutation(rust)
    near_s = np.array([shuffled[[j for j in n if j != i]].mean() for i, n in enumerate(neighbours)])
    assert corr > 0.3 and corr > 5 * abs(np.corrcoef(shuffled, near_s)[0, 1])


def test_plants_die_are_uprooted_and_replanted_in_the_planting_window(store, weekly):
    ev = store.read("plant_events").reset_index()
    died = ev[ev.event == "died"]
    replanted = ev[ev.event == "replanted"]
    assert len(died) > 50 and len(replanted) > 0
    (m0, d0), (m1, d1) = PLANTING_WINDOW
    for _, r in replanted.iterrows():
        day = r.day.date()
        assert (m0, d0) <= (day.month, day.day) <= (m1, d1)
        before = died[(died.tag == r.tag) & (died.day < r.day)]
        dug = ev[(ev.event == "uprooted") & (ev.tag == r.tag) & (ev.day <= r.day)]
        assert len(before) and len(dug)  # (dead, then uprooted, then replanted: same tag)
        assert 3 <= (dug.day.max() - before.day.max()).days <= 15
    wilt = died[died.cause == "quick wilt"]
    assert len(wilt) and wilt.tag.str.contains("-PP-").all()
    assert wilt.day.dt.month.between(6, 12).all()  # a monsoon disease
    # a replanted bush is a young bush in the next snapshot
    tag, day = replanted.iloc[0].tag, replanted.iloc[0].day
    after = weekly[(weekly.index > day) & (weekly["tag"] == tag)].iloc[0]
    assert after["status"] == "young" and after["age"] < 2


def test_scouts_are_mostly_right_but_human(store, weekly):
    obs = store.read("scouting_log").reset_index()
    graded = obs[obs.rust_class.notna()].copy()
    graded["snap"] = graded.day - timedelta(days=1)  # scouting Monday, snapshot Sunday
    snaps = weekly.reset_index().rename(columns={"day": "snap"})[["snap", "tag", "rust"]]
    m = graded.merge(snaps, on=["snap", "tag"])
    assert len(m) > 1000
    true = np.searchsorted(RUST_CLASS_EDGES, m.rust.to_numpy(), side="right")
    seen = m.rust_class.astype(int).to_numpy()
    agree = (true == seen).mean()
    assert 0.6 < agree < 0.97  # good, not perfect
    assert ((true >= 1) & (seen == 0)).any()  # light rust gets missed
    assert (np.abs(true - seen) <= 1).mean() > 0.97  # but rarely wildly wrong
    # pickers report dead bushes once, not every picking day
    dead_reports = obs[(obs.observer == "pickers")]
    assert (
        not dead_reports.duplicated(["tag"]).any()
        or len(dead_reports) < 2 * dead_reports.tag.nunique()
    )


def test_workers_days_match_the_harvest_book(store):
    wd = store.read("worker_daily").reset_index()
    picks = store.read("harvest_picks").reset_index()
    kg = wd.groupby("worker_code").kg_picked.sum()
    booked = picks.groupby("worker_code").kg.sum()
    assert np.allclose(kg.loc[booked.index], booked, atol=0.5)
    pickers = {w.code for w in worker_specs() if w.role == "picker"}
    sundays = wd[(wd.day.dt.weekday == 6) & wd.worker_code.isin(pickers)]
    assert (sundays.status == "day off").all()
    assert {"sick", "on leave", "at work"} <= set(wd.status)
    seasonal = {w.code: w for w in worker_specs() if w.contract_ends_on}
    for code, w in list(seasonal.items())[:5]:
        mine = wd[wd.worker_code == code]
        assert mine.day.min().date() >= w.hired_on and mine.day.max().date() <= w.contract_ends_on


def test_animals_hives_and_machines_have_daily_status(store):
    ed = store.read("entity_daily").reset_index()
    machines = ed[ed.entity.str.startswith("asset:")]
    assert (machines[machines.status == "faulty"].health == 0).all()
    ok = machines[machines.status == "operational"].health
    assert ok.between(0, 1).all() and ok.max() > 0.95
    hives = ed[ed.entity.str.startswith("hive:")]
    assert ((hives.status == "empty") == (hives.health == 0)).all()
    cows = ed[ed.entity.str.startswith("animal:")]
    assert set(cows.status) >= {"milking", "healthy"} or set(cows.status) >= {"milking"}
    assert (cows[cows.status == "under treatment"].health == 0.6).all()


# --- the twin's views -----------------------------------------------------------------


def test_truth_view_covers_every_plant_as_of_today(url):
    day = date(2026, 12, 20)
    h = health_payload(url, day, "truth")
    assert len(h["plants"]["tags"]) == 44_950
    statuses = {h["statuses"][s] for s in h["plants"]["status"]}
    assert "rust" in statuses and "healthy" in statuses
    assert any(k.startswith("worker:") for k in h["entities"])


def test_known_view_grows_with_scouting_and_never_sees_the_future(url):
    early = health_payload(url, date(2026, 12, 1), "known")
    later = health_payload(url, date(2027, 1, 15), "known")
    assert 0 < len(early["plants"]["tags"]) < len(later["plants"]["tags"]) < 44_950
    assert min(later["plants"]["obs_age_days"]) >= 0
    with psycopg.connect(url) as c:
        first = c.execute("SELECT min(day) FROM plant_observations").fetchone()[0]
    before = health_payload(url, first - timedelta(days=1), "known")
    with psycopg.connect(url) as c:  # (before any scouting: only what the estate itself dug out
        worked = {
            t
            for (t,) in c.execute(  # or replanted is known)
                "SELECT DISTINCT tag FROM plant_events WHERE day < %s"
                " AND event IN ('uprooted', 'replanted')",
                (first,),
            )
        }
    assert set(before["plants"]["tags"]) == worked


def test_entity_history_stops_at_today(url):
    day = date(2027, 1, 10)
    with psycopg.connect(url) as c:
        tag = c.execute(
            "SELECT tag FROM plant_observations WHERE day <= %s AND rust_class IS NOT NULL LIMIT 1",
            (day,),
        ).fetchone()[0]
    h = entity_health(url, f"plant:{tag}", day)
    assert h["history"] and max(p["t"] for p in h["history"]) <= day.isoformat()
    assert all(o["day"] <= day.isoformat() for o in h["observations"])
    assert h["known"]["status"] != "unknown"
    cow = entity_health(url, "animal:C04", day)
    assert cow["truth"]["status"] and max(p["t"] for p in cow["history"]) <= day.isoformat()
