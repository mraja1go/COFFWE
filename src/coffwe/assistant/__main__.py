# ruff: noqa: E501  (the test questions read better unbroken)
"""The estate assistant from the command line.

    uv run python -m coffwe.assistant ask "how much milk today?" [--think]
    uv run python -m coffwe.assistant eval [--think]   the test questions, scored

The eval asks questions whose answers the database knows (computed here with plain SQL)
and checks the assistant's answer contains the right number or name -- the honest way to
know whether a local model is good enough, and to compare models.
"""

import argparse
import json
import os
import re
import time
from datetime import timedelta

import psycopg


def _db() -> str:
    from dotenv import load_dotenv

    from coffwe.feed.ingest import psycopg_url

    load_dotenv(".env")
    return psycopg_url(os.environ["DATABASE_URL"])


def ask(question: str, think: bool = False, verbose: bool = True) -> tuple[str, list]:
    from coffwe.assistant.agent import run
    from coffwe.assistant.tools import EstateTools

    tools = EstateTools(_db())
    steps, answer = [], ""
    for ev in run(tools, [], question, think):
        if ev["type"] == "step":
            steps.append((ev["tool"], ev["args"]))
            if verbose:
                print(f"  · {ev['tool']} {json.dumps(ev['args'])[:160]}")
        elif ev["type"] in ("answer", "error"):
            answer = ev["text"]
    return answer, steps


def _n(x, nd=1) -> list[str]:
    """A number's acceptable spellings."""
    x = float(x)
    return [f"{x:.{nd}f}", str(round(x))] if nd else [str(round(x))]


LAST_PLANT_EVENT = "(SELECT DISTINCT ON (tag) tag, event FROM plant_events WHERE day <= %(d)s ORDER BY tag, day DESC, id DESC)"


def cases(db: str, which: str = "all") -> list[tuple[str, str, list[list[str]]]]:
    """(set, question, facts): each fact a list of acceptable spellings; the answer must contain
    every fact. Computed from the database now (the estate clock keeps moving)."""
    from coffwe.assistant.tools import estate_now

    with psycopg.connect(db) as c:
        now = estate_now(c)
        day = now.date()
        P = {
            "d": day,
            "now": now,
            "d1": day - timedelta(days=1),
            "d7": day - timedelta(days=7),
            "d28": day - timedelta(days=28),
        }

        def one(sql, **kw):
            return c.execute(sql, P | kw).fetchone()

        out: list[tuple[str, str, list[list[str]]]] = []
        if which in ("facts", "all"):
            last = one("SELECT max(time) FROM entity_state WHERE time <= %(now)s")[0]
            at_work = one(
                "SELECT count(*) FROM entity_state WHERE time = %(t)s AND entity LIKE 'worker:%%' AND status = 'at work'",
                t=last,
            )[0]

            def dead(like):
                return one(
                    f"SELECT count(*) FROM {LAST_PLANT_EVENT} e WHERE event IN ('died', 'uprooted') AND tag LIKE %(l)s",
                    l=like,
                )[0]

            rain = one(
                "SELECT day FROM weather_register WHERE rain_mm >= 1 AND day <= %(d)s ORDER BY day DESC LIMIT 1"
            )
            fail = one(
                "SELECT a.code FROM asset_events e JOIN assets a ON a.id = e.asset_id WHERE e.event_type = 'failure'"
                " AND e.occurred_on <= %(d)s ORDER BY e.occurred_on DESC, e.id DESC LIMIT 1"
            )
            milk_y = one("SELECT sum(litres) FROM milkings WHERE milked_on = %(d1)s")[0]
            rust = one(
                "SELECT split_part(tag, '-', 1) FROM plant_observations WHERE source IN ('person', 'rover') AND day > %(d28)s"
                " AND day <= %(d)s AND rust_class IS NOT NULL GROUP BY 1 ORDER BY avg((rust_class >= 2)::int) DESC LIMIT 1"
            )
            absc = one("SELECT count(*) FROM bee_colonies WHERE end_reason = 'absconded'")[0]
            this9 = day.replace(day=9)
            last9 = (day.replace(day=1) - timedelta(days=1)).replace(day=9)
            m9 = [
                one("SELECT sum(litres) FROM milkings WHERE milked_on = %(x)s", x=x)[0]
                for x in (last9, this9)
            ]
            out += [
                (
                    "facts",
                    "How many workers were at work on the latest day recorded?",
                    [[str(at_work)]],
                ),
                (
                    "facts",
                    "How many dead plants or gaps are there in block B1 right now?",
                    [[str(dead("B1-%"))]],
                ),
                (
                    "facts",
                    "When did it last rain on the estate (1 mm or more)?",
                    [[rain[0].isoformat(), rain[0].strftime("%-d %B"), rain[0].strftime("%-d %b")]],
                ),
                ("facts", "Which machine broke down most recently, and when?", [[fail[0]]]),
                ("facts", "How much milk did the herd give yesterday?", [_n(milk_y)]),
                (
                    "facts",
                    "Which block has the most rust in scouting over the last four weeks?",
                    [[rust[0]]],
                ),
                ("facts", "How many bee colonies have absconded so far?", [[str(absc)]]),
                (
                    "facts",
                    "How many dead plants or gaps are there on the whole estate right now?",
                    [[str(dead("%"))]],
                ),
                (
                    "facts",
                    "What is the difference in milk between the 9th of last month and the 9th of this month?",
                    [_n(abs(float(m9[1]) - float(m9[0])))]
                    if all(m9) and this9 < day
                    else [["no", "not"]],
                ),
            ]
        if which in ("hard", "all"):

            def count(where, **kw):
                return one(
                    f"""SELECT count(*), count(*) FILTER (WHERE coalesce(l.event, '') NOT IN ('died', 'uprooted'))
                    FROM plants p JOIN species s ON s.id = p.species_id JOIN blocks b ON b.id = p.block_id
                    LEFT JOIN {LAST_PLANT_EVENT} l ON l.tag = p.tag WHERE {where}""",
                    **kw,
                )

            b2 = count("b.code = 'B2' AND s.category = 'coffee'")
            pp = count("s.code = 'PP'")
            b4 = count("b.code = 'B4' AND s.code = 'AR'")
            shade = count("s.category = 'shade'")
            pickers = one("SELECT count(*) FROM workers WHERE role = 'picker'")[0]
            big = one("SELECT code FROM blocks ORDER BY area_acres DESC LIMIT 1")[0]
            verm = one(
                "SELECT sum(m.quantity) FROM inventory_movements m JOIN inventory_items i ON i.id = m.item_id"
                " WHERE i.code = 'VERMICOMPOST' AND m.occurred_at <= %(now)s"
            )[0]
            yr = day.year - 1
            honey = one(
                "SELECT sum(honey_kg) FROM honey_harvests WHERE extract(year FROM harvested_on) = %(y)s",
                y=yr,
            )[0]
            cause = one(
                "SELECT cause FROM plant_events WHERE event = 'died' AND day <= %(d)s GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"
            )[0]
            herd = one("SELECT count(*) FROM cattle WHERE status = 'active'")[0]
            worst = one(
                f"SELECT split_part(tag, '-', 1) FROM {LAST_PLANT_EVENT} e WHERE event IN ('died', 'uprooted') GROUP BY 1 ORDER BY count(*) DESC LIMIT 1"
            )[0]
            worst_cause = one(
                "SELECT cause FROM plant_events WHERE event = 'died' AND day <= %(d)s AND tag LIKE %(l)s"
                " GROUP BY 1 ORDER BY count(*) DESC LIMIT 1",
                l=f"{worst}-%",
            )[0]
            cow = one(
                "SELECT c.code, c.name, sum(m.litres) FROM milkings m JOIN cattle c ON c.id = m.cattle_id"
                " WHERE m.milked_on > %(d7)s AND m.milked_on <= %(d)s GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 1"
            )
            aw = one(
                "SELECT value FROM twin_state WHERE entity = 'block:B7' AND attribute = 'available_water'"
                " AND source = 'estimated' AND time <= %(now)s ORDER BY time DESC LIMIT 1"
            )
            mon = (day.replace(day=1) - timedelta(days=1)).replace(day=1)
            pick = one(
                "SELECT sum(r.picked_kg) FROM picking_register r WHERE r.picked_on >= %(a)s AND r.picked_on < %(b)s",
                a=mon,
                b=day.replace(day=1),
            )[0]
            pick_b = one(
                "SELECT b.code FROM picking_register r JOIN blocks b ON b.id = r.block_id WHERE r.picked_on >= %(a)s"
                " AND r.picked_on < %(b)s GROUP BY 1 ORDER BY sum(r.picked_kg) DESC LIMIT 1",
                a=mon,
                b=day.replace(day=1),
            )
            mname = mon.strftime("%B %Y")
            out += [
                ("hard", "How many coffee plants are in block B2?", [[str(b2[0]), str(b2[1])]]),
                (
                    "hard",
                    "How many black pepper vines are there on the whole estate?",
                    [[str(pp[0]), str(pp[1])]],
                ),
                ("hard", "How many Arabica plants are in block B4?", [[str(b4[0]), str(b4[1])]]),
                (
                    "hard",
                    "How many shade trees are there on the estate?",
                    [[str(shade[0]), str(shade[1])]],
                ),
                ("hard", "How many pickers does the estate employ?", [[str(pickers)]]),
                ("hard", "Which block is the largest by area?", [[big]]),
                ("hard", "How much vermicompost is in the stores now?", [_n(verm)]),
                ("hard", f"How much honey was harvested in {yr} in total?", [_n(honey)]),
                ("hard", "What has been the most common cause of plant deaths so far?", [[cause]]),
                ("hard", "How many cattle are in the herd?", [[str(herd)]]),
                (
                    "hard",
                    "Which block has the most dead plants or gaps right now, and what killed most of the plants that died there?",
                    [[worst], [worst_cause]],
                ),
                (
                    "hard",
                    "Which cow gave the most milk over the last 7 days, and how much?",
                    [[cow[0], cow[1]], _n(cow[2])],
                ),
                (
                    "hard",
                    "Is block B7 short of water right now? Give its available water and the main reason.",
                    [
                        [f"{round(aw[0] * 100)}%", f"{round(aw[0] * 100)} %", f"{aw[0]:.2f}"],
                        ["rain"],
                    ],
                ),
                (
                    "hard",
                    f"How much coffee cherry was picked in {mname}, and which block gave the most?",
                    [_n(pick, 0), [pick_b[0]]] if pick else [["no", "not"]],
                ),
            ]
    return out


def _matches(expected: str, answer: str) -> bool:
    """A name or date appears; a number appears within 1% (34.14 is 34.1)."""
    try:
        want = float(expected)
    except ValueError:
        return re.search(rf"(?<![\w-]){re.escape(expected)}(?![\w])", answer, re.I) is not None
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", expected):
        return expected in answer
    nums = [float(n) for n in re.findall(r"(?<![\w.-])\d+(?:\.\d+)?", answer.replace(",", ""))]
    tol = max(0.01 * abs(want), 0.005 if abs(want) < 1 else 0.05)
    return any(abs(n - want) <= tol for n in nums)


def evaluate(think: bool = False, which: str = "all") -> dict:
    db = _db()
    rows = []
    n = len(cases(db, which))
    for i in range(n):
        group, q, facts = cases(db, which)[
            i
        ]  # (recomputed each time: the estate clock keeps moving)
        t0 = time.time()
        a, steps = ask(q, think, verbose=False)
        got = [any(_matches(x, a) for x in alts) for alts in facts]
        hit = all(got)
        rows.append(
            {
                "set": group,
                "q": q,
                "expected": facts,
                "answer": a,
                "right": hit,
                "seconds": round(time.time() - t0, 1),
                "steps": [s[0] for s in steps],
            }
        )
        print(
            f"{'✓' if hit else '✗'} {rows[-1]['seconds']:5.1f}s {len(steps):2d} steps  [{group}] {q}"
        )
        if not hit:
            print(f"      expected {[f[0] for f in facts]}; said: {a[:260]!r}")
    print()
    for g in sorted({r["set"] for r in rows}):
        rs = [r for r in rows if r["set"] == g]
        secs = sorted(r["seconds"] for r in rs)
        print(
            f"{g}: {sum(r['right'] for r in rs)} of {len(rs)} right; median {secs[len(secs) // 2]} s,"
            f" {sum(len(r['steps']) for r in rs) / len(rs):.1f} tool steps per question"
        )
    from pathlib import Path

    Path("data/assistant").mkdir(parents=True, exist_ok=True)
    Path(f"data/assistant/eval-{which}.json").write_text(json.dumps(rows, indent=1, default=str))
    return {"rows": rows}


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m coffwe.assistant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--think", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("--think", action="store_true")
    e.add_argument("--set", default="all", choices=["facts", "hard", "all"])
    args = ap.parse_args()
    if args.cmd == "ask":
        answer, _ = ask(args.question, args.think)
        print("\n" + answer)
    else:
        evaluate(args.think, args.set)


if __name__ == "__main__":
    main()
