"""The orchestrator: runs the brains, settles what they want between them, and routes it.

Each run:
  1. every brain that is on proposes, from the same picture of what the estate knows;
  2. repeats are dropped: a job already ordered, a proposal already waiting in the Inbox (it is
     refreshed instead), or one you rejected in the last REJECTED_DAYS days;
  3. clashes are settled: a spray and an irrigation on the same block and day (the water
     washes the spray off) -- one that can go ahead beats one waiting for you, then the more
     urgent wins;
  4. shared things are shared out, the same way round: pickers, water above the reservoir's
     reserve, the field gangs; what doesn't fit is a conflict;
  5. routed: a brain allowed to act sends what is inside its limits and free of conflicts as
     an order; everything else goes to the Inbox, saying why.
Every proposal, and the run itself, is written down.
"""

from collections.abc import Callable
from datetime import timedelta

import psycopg

from coffwe.brains.core import Brain, Proposal
from coffwe.brains.situation import Situation

REJECTED_DAYS = 3
FIELD_GANGS_PER_DAY = 3  # spray / glean jobs the field gangs can take on in a day
MECHANIC_JOBS_PER_DAY = 2  # machine services the workshop can do in a day


def _day(p: Proposal):
    return p.start.astimezone(p.start.tzinfo).date()


def capacities(sit: Situation) -> dict[str, float]:
    """How much of each shared thing there is to share (per day)."""
    from coffwe.sim.policy import DEFAULTS

    cap = {
        "pickers": float(sit.pickers_available(sit.tomorrow)),
        "field_gang": float(FIELD_GANGS_PER_DAY),
        "mechanic": float(MECHANIC_JOBS_PER_DAY),
    }
    # water: what the reservoir holds (from its level probe) above the reserve to keep
    held = sit.reservoir_m3
    reserve = float(sit.policy.get("reservoir_reserve_m3", DEFAULTS.get("reservoir_reserve_m3", 0)))
    if held is not None:
        cap["water_m3"] = max(0.0, held - reserve)
    return cap


def _same_job(order: dict, p: Proposal) -> bool:
    a, b = order["params"], p.params
    if a.get("action") != b.get("action"):
        return False
    if any(a.get(k) != b.get(k) for k in ("block", "hive", "asset") if k in a or k in b):
        return False
    return order["start"].astimezone(p.start.tzinfo).date() == _day(p)


def _share_pickers(ps: list[Proposal], have: float | None) -> None:
    """More pickers wanted than there are: share them out by need across every block that
    wants some (largest remainder), as an estate manager does -- not all to the most urgent.
    (Over-ripe cherry already counts double in each block's need.)"""
    from coffwe.estate_data import apportion

    if have is None:
        return
    by_day: dict = {}
    for p in ps:
        if p.uses.get("pickers"):
            by_day.setdefault(_day(p), []).append(p)
    for group in by_day.values():
        wanted = {id(p): int(p.uses["pickers"]) for p in group}
        if sum(wanted.values()) <= have:
            continue
        share = apportion(int(have), wanted)
        for p in group:
            n, need = share.get(id(p), 0), wanted[id(p)]
            p.detail["pickers_wanted"] = need
            if n <= 0:
                p.conflict = (
                    f"not enough pickers: {need} wanted; the {int(have)} went to blocks by need"
                )
                continue
            p.params = p.params | {"pickers": n}
            p.uses = p.uses | {"pickers": n}
            p.title = p.title.replace(f"{need} pickers", f"{n} pickers")
            p.evidence += f" (Wanted {need}; the {int(have)} pickers were shared out by need.)"


def _first(p: Proposal) -> tuple[bool, int]:
    """Who goes first for shared things and in clashes: what can go ahead now (inside its
    brain's limits) before what must wait for you, then the more urgent. (P5 M4: sprays lost
    clashes to dry-spell irrigation that needed your OK and never came -- and kept the field
    gangs they'd been given, so no block was sprayed for three weeks while the borer rose.)"""
    return (p.outside_limits is not None, p.rank)


def _clashes(ps: list[Proposal]) -> None:
    by = {}
    for p in ps:
        if p.conflict is None and p.params.get("block"):
            by.setdefault((p.params["block"], _day(p)), []).append(p)
    for group in by.values():
        acts = {p.params.get("action") for p in group}
        if {"spray", "irrigate"} <= acts:
            # (only the spray and the water clash; a picking crew on the block is no part of it
            # -- P5 M4: a crew "won" and blocked both, delaying a borer spray five days)
            rivals = [p for p in group if p.params.get("action") in ("spray", "irrigate")]
            keep = min(rivals, key=_first)  # (one that can go ahead beats one waiting for you)
            for p in rivals:
                if p is not keep:
                    p.conflict = f"clashes with '{keep.title}' (same block, same day)"


def settle(sit: Situation, ps: list[Proposal]) -> list[Proposal]:
    """Drop repeats, share out what's limited, settle clashes. Returns what's left."""
    from coffwe.sim.controls import DAY_ORDERS

    for p in ps:  # a whole-day order (irrigation, picking crews) starts at midnight: one timed
        # later in the day is moved to the next day by the estate (M4 found every crew a day late)
        if p.params.get("action") in DAY_ORDERS and (p.start.hour or p.start.minute):
            p.start = p.start.replace(hour=0, minute=0, second=0, microsecond=0)
    kept = [p for p in ps if not any(_same_job(o, p) for o in sit.open_orders)]
    rejected = {
        k
        for (k,) in sit.rows(
            "SELECT key FROM brain_proposals WHERE status = 'rejected' AND decided_at > %s",
            (sit.now - timedelta(days=REJECTED_DAYS),),
        )
    }
    kept = [p for p in kept if p.key not in rejected]
    _clashes(kept)  # (first: a proposal that loses a clash mustn't keep a share of anything)
    kept_ok = [p for p in kept if p.conflict is None]
    cap = capacities(sit)
    _share_pickers(kept_ok, cap.get("pickers"))
    used: dict = {}
    for p in sorted(kept_ok, key=_first):
        for k, need in p.uses.items():
            have = cap.get(k)
            if have is None or k == "pickers":
                continue
            day_used = used.setdefault((k, _day(p)), 0.0)
            if k == "pickers" and day_used + need > have + 1e-9 and have - day_used >= 1:
                # (pickers can be split: send the crew there is, and say so)
                n = int(have - day_used)
                p.detail["pickers_wanted"] = int(need)
                p.params = p.params | {"pickers": n}
                p.title = p.title.replace(f"{int(need)} pickers", f"{n} pickers")
                p.evidence += f" (Wanted {int(need)}; {n} left after more urgent blocks.)"
                p.uses = p.uses | {"pickers": n}
                need = n
            if day_used + need > have + 1e-9:
                left = max(0, have - day_used)
                p.conflict = f"not enough {k.replace('_', ' ')}: {need:g} wanted, {left:g} left"
                break
        else:
            for k, need in p.uses.items():
                used[(k, _day(p))] = used.get((k, _day(p)), 0.0) + need
    return kept


def run(
    conn: psycopg.Connection,
    now,
    brains: list[Brain],
    send: Callable[[Proposal], dict],
    kind: str = "nightly",
    set_ready: Callable[[str, bool, str], None] | None = None,
) -> dict:
    sit = Situation(conn, now)
    from coffwe.brains import by_engine

    brains = by_engine(sit, brains)  # (Phase 6: rules or learned, brain by brain)
    levels = {b.name: sit.level(b.name) for b in brains}
    proposals, errors, waiting = [], {}, {}
    for b in brains:
        if levels[b.name] == "off":
            continue
        # Ready to take over? (the estimates its rules need are there) -- until it is, the
        # baseline keeps doing the job and nothing of this brain's is sent
        why_not = b.not_ready(sit)
        ready = why_not is None
        if set_ready is not None and ready != bool(sit.policy.get(f"brain_{b.name}_ready")):
            set_ready(b.name, ready, why_not or "it has the estimates it needs")
        if not ready:
            waiting[b.name] = why_not
            continue
        proposals += b.propose(sit)
        if b.errors:
            errors[b.name] = b.errors
    proposals = settle(sit, proposals)
    summary = {"proposed": len(proposals), "sent": 0, "inbox": 0, "refreshed": 0, "failed": 0}
    if waiting:
        summary["not_ready"] = waiting
    for p in proposals:
        acting = levels[p.brain] == "act" and not p.outside_limits and not p.conflict
        why = (
            p.outside_limits or p.conflict or (None if acting else "the brain advises: you decide")
        )
        waiting = conn.execute(
            "SELECT id FROM brain_proposals WHERE key = %s AND status = 'pending'", (p.key,)
        ).fetchone()
        if waiting and not acting:
            conn.execute(
                "UPDATE brain_proposals SET made_at = %s, title = %s, evidence = %s, urgency = %s,"
                " params = %s, start_at = %s, why_inbox = %s, detail = %s WHERE id = %s",
                (
                    sit.now,
                    p.title,
                    p.evidence,
                    p.urgency,
                    _j(p.params),
                    p.start,
                    why,
                    _j(p.detail),
                    waiting[0],
                ),
            )
            summary["refreshed"] += 1
            continue
        status, control, decided_by = "pending", None, None
        if acting:
            try:
                control = send(p)
                status, decided_by = "sent", "brain (within its limits)"
                summary["sent"] += 1
            except Exception as e:
                status, why = "failed", f"the estate refused the order: {e}"[:160]
                summary["failed"] += 1
        else:
            summary["inbox"] += 1
        if waiting:  # (it went ahead after all: the waiting copy is superseded)
            conn.execute(
                "UPDATE brain_proposals SET status = 'superseded' WHERE id = %s", (waiting[0],)
            )
        conn.execute(
            "INSERT INTO brain_proposals (made_at, brain, rule, key, title, evidence, urgency,"
            " params, start_at, route, why_inbox, status, decided_at, decided_by, control_id,"
            " detail)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                sit.now,
                p.brain,
                p.rule,
                p.key,
                p.title,
                p.evidence,
                p.urgency,
                _j(p.params),
                p.start,
                "auto" if acting else "inbox",
                None if acting else why,
                status,
                sit.now if acting else None,
                decided_by,
                (control or {}).get("id"),
                _j(p.detail | ({"why_failed": why} if status == "failed" else {})),
            ),
        )
    expired = conn.execute(
        "UPDATE brain_proposals SET status = 'expired' WHERE status = 'pending' AND start_at < %s",
        (sit.at(sit.today),),
    ).rowcount
    summary |= {"expired": expired, "errors": errors}
    conn.execute(
        "INSERT INTO brain_runs (at, kind, levels, summary) VALUES (%s, %s, %s, %s)",
        (sit.now, kind, _j(levels), _j(summary)),
    )
    conn.commit()
    return summary


def _j(d):
    import json
    from decimal import Decimal

    from psycopg.types.json import Jsonb

    def plain(o):  # (numbers straight from the database, dates: never crash a plan on them)
        return float(o) if isinstance(o, Decimal) else str(o)

    return Jsonb(d, dumps=lambda x: json.dumps(x, default=plain))
