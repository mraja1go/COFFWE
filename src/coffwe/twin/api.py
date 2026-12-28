"""The twin's web API and the web app it serves.

    uv run python -m coffwe.twin serve          # http://127.0.0.1:8000

Endpoints
    GET /                         the web app (static single page)
    GET /api/world                the land: blocks, boundary, water, terrain, buildings
    GET /api/entities             every placed entity (plants, animals, machines, people ...)
    GET /api/entity/{key}         one entity: place, estate record, live picture
    GET /api/area/{code}          one block / area: description, live conditions, plant health
    GET /api/health?view=truth|known   every entity's health/status as of the estate's today
    GET /api/state                the twin's current picture of the estate
    GET /api/history/{sensor}     a sensor's readings up to "now" (raw, or hourly rollup)
    GET /api/stream               server-sent events: the state, pushed as it changes
    GET /api/twin                 twin run info (model fingerprint, re-sync)
    GET /api/estate               the living estate: clock, how far it has simulated
    POST /api/estate/clock        {"speed": 60} / {"running": false}: run it faster, pause

A background task ticks the twin once a (real) second; every endpoint answers "as of"
the estate clock, never the wall clock.
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from pathlib import Path

import psycopg
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from coffwe.twin.health import IST, area_counts, entity_health, health_payload
from coffwe.twin.service import TwinService, to_json
from coffwe.twin.worldstore import (
    area_detail,
    ensure_world,
    entities_payload,
    entity_detail,
    world_payload,
)

STATIC = Path(__file__).parent / "static"
TICK_S = 1.0
LIVE_TICK_S = 0.5
RAW_HISTORY_MAX = timedelta(days=4)  # beyond this, serve the hourly rollup


def create_app(db_url: str, tick_s: float = TICK_S, live=None) -> FastAPI:
    """`live`: a coffwe.live.service.LiveEstate to run alongside the twin (optional)."""
    service = TwinService(db_url)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.run = await asyncio.to_thread(service.start)
        await asyncio.to_thread(ensure_world, db_url)  # re-seeding the DB empties it
        await asyncio.to_thread(service.tick)

        async def loop():
            while True:
                await asyncio.sleep(tick_s)
                try:
                    await asyncio.to_thread(service.tick)
                except psycopg.Error:
                    pass  # a database hiccup shouldn't kill the twin; try next tick

        async def live_loop():  # the estate itself: simulate whatever hours the clock passed
            while True:
                try:
                    await asyncio.to_thread(live.tick)
                    app.state.live_error = None
                except Exception as exc:  # keep the estate alive; report loudly, retry
                    import traceback

                    first = getattr(app.state, "live_error", None) is None
                    app.state.live_error = {
                        "error": f"{type(exc).__name__}: {exc}"[:500],
                        "since": (getattr(app.state, "live_error", None) or {}).get("since")
                        or str(live.s.estate.day),
                    }
                    if first:  # (the full story once; it repeats every tick until fixed)
                        traceback.print_exc()
                    print(f"live estate tick failed: {exc!r}"[:300], flush=True)
                if live.stepped:  # the stepped clock: move on as soon as everyone is ready
                    try:
                        moved = await asyncio.to_thread(live.pace)
                    except Exception as exc:
                        print(f"stepped clock: {exc!r}"[:300], flush=True)
                        moved = False
                    await asyncio.sleep(0.0 if moved else 0.05)
                    continue
                await asyncio.sleep(LIVE_TICK_S)

        tasks = [asyncio.create_task(loop())]
        if live is not None:
            tasks.append(asyncio.create_task(live_loop()))
        yield
        for t in tasks:
            t.cancel()

    app = FastAPI(title="COFFWE digital twin", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.add_middleware(GZipMiddleware, minimum_size=2000)  # entities: ~6 MB -> ~1 MB

    @app.middleware("http")
    async def revalidate_app_files(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"  # always check for a newer app
        return response

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    world_cache: dict = {}

    @app.get("/api/world")
    async def world():
        if "w" not in world_cache:
            world_cache["w"] = await asyncio.to_thread(world_payload)
        return world_cache["w"]

    @app.get("/api/entities")
    async def entities():
        return await asyncio.to_thread(entities_payload, db_url)

    def live_state():
        state = getattr(service, "state", None)
        return _jsonable(state) if state else None

    def today():
        return service.estate_now().astimezone(IST).date()

    health_cache: dict = {}

    @app.get("/api/health")
    async def health(view: str = "truth"):
        if view not in ("truth", "known"):
            raise HTTPException(400, "view must be 'truth' or 'known'")
        day = today()
        if health_cache.get(view, (None,))[0] != day:  # recompute once per estate day
            health_cache[view] = (day, await asyncio.to_thread(health_payload, db_url, day, view))
        return health_cache[view][1]

    @app.get("/api/entity/{key}")
    async def entity(key: str):
        got = await asyncio.to_thread(entity_detail, db_url, key, live_state())
        if got is None:
            raise HTTPException(404, f"unknown entity {key!r}")
        got["health"] = await asyncio.to_thread(entity_health, db_url, key, today())
        return got

    @app.get("/api/area/{code}")
    async def area(code: str):
        out = area_detail(code, live_state())
        if out.get("name"):  # a block: how its plants are doing, in both views
            out["plant_status"] = await asyncio.to_thread(area_counts, db_url, code, today())
        return out

    # --- the living estate (only when running under `python -m coffwe.live`) ----------

    @app.get("/api/estate")
    async def estate_status():
        if live is None:
            return {"live": False}
        return {"live": True, **live.status(), "error": getattr(app.state, "live_error", None)}

    @app.post("/api/estate/clock")
    async def estate_clock(body: dict):
        if live is None:
            raise HTTPException(
                409, "the estate isn't running live (start: python -m coffwe.live run)"
            )
        try:
            out = await asyncio.to_thread(
                live.set_clock, speed=body.get("speed"), running=body.get("running")
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        service.tick()  # the twin sees the new clock straight away
        return out

    # --- your controls: Nature (simulator) and Manage (the estate's management) ----------

    def need_live():
        if live is None:
            raise HTTPException(409, "the estate isn't running live (python -m coffwe.live run)")

    @app.get("/api/estate/controls")
    async def list_controls():
        need_live()
        from coffwe.sim.controls import SCENARIOS
        from coffwe.sim.estate import OUTBREAKS

        return {
            "controls": live.controls(),
            "scenarios": {k: {"about": v[0], "days": v[2]} for k, v in SCENARIOS.items()},
            "outbreaks": {
                k: {"plants": list(v[0]), "radius_m": v[1], "severity": v[2]}
                for k, v in OUTBREAKS.items()
            },
            "estate_now": live.s.estate.now.isoformat(),
        }

    @app.get("/api/estate/policies")
    async def policies():
        need_live()
        return {"groups": live.policies()}

    @app.get("/api/agents")
    async def agents(ahead_min: int = 30, view: str = "truth"):
        """People, cattle and vehicles: view=truth (the simulator's tracks around now) or
        view=known (what the badges, GPS units and collars have reported, twin side)."""
        if view == "known":
            from coffwe.twin.tracking import known_positions

            now = service.estate_now()
            return {
                "now_ms": int(now.timestamp() * 1000),
                "known": await asyncio.to_thread(known_positions, db_url, now),
            }
        if live is None:
            return {"agents": []}
        return await asyncio.to_thread(live.agents, 3, max(5, min(ahead_min, 120)))

    @app.get("/api/estate/fertilizer")
    async def fertilizer():
        need_live()
        return live.fertilizer()

    @app.get("/api/twin")
    async def twin_estimates():
        """The twin's latest belief about every estimated entity: value +- sd (M4)."""
        from coffwe.twin.views import latest_estimates

        now = await asyncio.to_thread(service.estate_now)
        return {
            "as_of": now.isoformat(),
            "estimates": await asyncio.to_thread(latest_estimates, db_url, now),
        }

    @app.get("/api/twin/events")
    async def twin_events(limit: int = 100):
        """The reconciliation log: what the twin inferred happened, and how it checked out."""
        from coffwe.twin.views import events

        now = await asyncio.to_thread(service.estate_now)
        return {"events": await asyncio.to_thread(events, db_url, now, min(limit, 500))}

    @app.get("/api/twin/score")
    async def twin_score():
        """Truth vs twin: the live simulator grades the twin's latest estimates."""
        from coffwe.twin.views import latest_estimates, score

        if live is None:
            return {"available": False}
        now = await asyncio.to_thread(service.estate_now)
        est = await asyncio.to_thread(latest_estimates, db_url, now)
        truth = await asyncio.to_thread(live.truth_snapshot)
        return {"available": True, "as_of": now.isoformat()} | score(est, truth)

    @app.get("/api/twin/alerts")
    async def twin_alerts():
        """Open alerts (sensors, stations, blocks, cows, hives, machines, stores) and the
        ones resolved in the last few days."""
        from coffwe.twin.views import alerts

        now = await asyncio.to_thread(service.estate_now)
        return {"as_of": now.isoformat(), "alerts": await asyncio.to_thread(alerts, db_url, now)}

    @app.get("/api/stores")
    async def stores_view():
        """Inputs on hand (with days of cover and the next requirement) and produce by stage."""
        from coffwe.twin.views import stores

        now = await asyncio.to_thread(service.estate_now)
        return await asyncio.to_thread(stores, db_url, now)

    @app.get("/api/twin/forecasts")
    async def twin_forecasts():
        """Tonight's forecasts from the models (M6), and the fault detector's second opinions."""
        from coffwe.twin.views import forecasts

        now = await asyncio.to_thread(service.estate_now)
        return {"as_of": now.isoformat()} | await asyncio.to_thread(forecasts, db_url, now)

    @app.get("/api/twin/scoreboard")
    async def twin_scoreboard(days: int = 90):
        """Past forecasts graded against the answer key and against the estate's records."""
        from coffwe.twin.views import forecast_score

        now = await asyncio.to_thread(service.estate_now)
        return await asyncio.to_thread(forecast_score, db_url, now, min(max(days, 7), 365))

    # --- Phase 5: the AI brains and the Inbox ----------------------------------------------

    def _brain_send(p):
        return live.add_control(
            "order", p.params, p.start, None, f"{p.brain} brain · {p.rule}: {p.title}"[:200]
        )

    def _brain_ready(brain, ready, why):  # (Plan now sets the ready switches too)
        return live.add_control(
            "policy",
            {f"brain_{brain}_ready": ready},
            None,
            None,
            f"{brain} brain {'ready to take over' if ready else 'not ready'}: {why}"[:200],
        )

    @app.get("/api/brains")
    async def brains_status():
        """Each brain, its level (off / advise / act), its rules, and the last plan."""
        from coffwe.brains import all_brains
        from coffwe.brains.learned import LEARNED
        from coffwe.brains.situation import Situation

        def read():
            with psycopg.connect(db_url) as c:
                now = c.execute("SELECT estate_now()").fetchone()[0]
                sit = Situation(c, now)
                last = c.execute(
                    "SELECT at, kind, summary FROM brain_runs ORDER BY id DESC LIMIT 1"
                ).fetchone()
                pending = c.execute(
                    "SELECT brain, count(*) FROM brain_proposals WHERE status = 'pending'"
                    " GROUP BY 1"
                ).fetchall()
                return {
                    "brains": [
                        {
                            "name": b.name,
                            "title": b.title,
                            "about": b.about,
                            "level": sit.level(b.name),
                            "ready": bool(sit.policy.get(f"brain_{b.name}_ready")),
                            "engine": sit.policy.get(f"brain_{b.name}_engine", "rules"),
                            "learned_available": b.name in LEARNED,
                            "rules": [{"name": r.name, "about": r.about} for r in b.rules],
                        }
                        for b in all_brains()
                    ],
                    "last_run": None
                    if not last
                    else {"at": last[0].isoformat(), "kind": last[1], "summary": last[2]},
                    "pending": dict(pending),
                }

        return await asyncio.to_thread(read)

    @app.post("/api/brains/levels")
    async def brains_levels(body: dict):
        """Set brains' authority: {"water": "act", "harvest": "advise", ...}."""
        need_live()
        params = {f"brain_{k}": v for k, v in body.items()}
        try:
            return await asyncio.to_thread(
                live.add_control, "policy", params, None, None, "AI brains: authority"
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/brains/run")
    async def brains_run():
        """Plan now (as the evening plan does): every brain that is on proposes for tomorrow."""
        need_live()
        from coffwe.brains import all_brains
        from coffwe.brains.orchestrator import run

        def go():
            with psycopg.connect(db_url) as c:
                now = c.execute("SELECT estate_now()").fetchone()[0]
                return run(c, now, all_brains(), _brain_send, kind="manual", set_ready=_brain_ready)

        return await asyncio.to_thread(go)

    @app.get("/api/brains/proposals")
    async def brain_proposals(status: str = "pending", limit: int = 100):
        """The Inbox (status=pending) or history (status=all / sent / rejected ...)."""

        def read():
            with psycopg.connect(db_url) as c:
                q = (
                    "SELECT id, made_at, brain, rule, title, evidence, urgency, params, start_at,"
                    " route, why_inbox, status, decided_at, decided_by, control_id, detail"
                    " FROM brain_proposals"
                )
                args: list = []
                if status != "all":
                    q += " WHERE status = %s"
                    args.append(status)
                q += " ORDER BY id DESC LIMIT %s"
                args.append(min(limit, 500))
                cols = (
                    "id",
                    "made_at",
                    "brain",
                    "rule",
                    "title",
                    "evidence",
                    "urgency",
                    "params",
                    "start_at",
                    "route",
                    "why_inbox",
                    "status",
                    "decided_at",
                    "decided_by",
                    "control_id",
                    "detail",
                )
                out = []
                for r in c.execute(q, args).fetchall():
                    d = dict(zip(cols, r, strict=True))
                    for k in ("made_at", "start_at", "decided_at"):
                        d[k] = d[k].isoformat() if d[k] else None
                    out.append(d)
                return {"proposals": out}

        return await asyncio.to_thread(read)

    @app.post("/api/brains/proposals/{pid}/{verb}")
    async def brain_decide(pid: int, verb: str, body: dict | None = None):
        """approve (optionally with edited params) -> the order goes to the estate; reject."""
        need_live()
        if verb not in ("approve", "reject"):
            raise HTTPException(400, "approve or reject")

        def go():
            with psycopg.connect(db_url) as c:
                row = c.execute(
                    "SELECT params, start_at, title, brain, rule, status FROM brain_proposals"
                    " WHERE id = %s",
                    (pid,),
                ).fetchone()
                if row is None or row[5] != "pending":
                    raise HTTPException(404, "no such proposal waiting (decided already?)")
                now = c.execute("SELECT estate_now()").fetchone()[0]
                if verb == "reject":
                    c.execute(
                        "UPDATE brain_proposals SET status = 'rejected', decided_at = %s,"
                        " decided_by = 'you', detail = detail || %s WHERE id = %s",
                        (now, json.dumps({"reason": (body or {}).get("reason", "")}), pid),
                    )
                    return {"id": pid, "status": "rejected"}
                params = row[0] | {
                    k: v for k, v in ((body or {}).get("params") or {}).items() if k != "action"
                }
                ctl = live.add_control(
                    "order",
                    params,
                    row[1],
                    None,
                    f"{row[3]} brain · {row[4]}: {row[2]} (you approved)"[:200],
                )
                c.execute(
                    "UPDATE brain_proposals SET status = 'sent', decided_at = %s,"
                    " decided_by = 'you', control_id = %s, params = %s WHERE id = %s",
                    (now, ctl["id"], json.dumps(params), pid),
                )
                return {"id": pid, "status": "sent", "control": ctl}

        try:
            return await asyncio.to_thread(go)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    # --- the estate assistant (a local language model over all the estate's data) ----------

    assistant_tools = {}

    def _assistant():
        from coffwe.assistant.tools import EstateTools

        if "t" not in assistant_tools:
            assistant_tools["t"] = EstateTools(db_url, live)
        return assistant_tools["t"]

    @app.get("/api/assistant/status")
    async def assistant_status():
        from coffwe.assistant.agent import status

        return await asyncio.to_thread(status)

    @app.post("/api/assistant/chat")
    async def assistant_chat(body: dict):
        """Ask a question: a stream of JSON lines -- each tool step, then the answer."""
        import json

        from coffwe.assistant.agent import run

        tools = _assistant()
        question = str(body.get("question") or "").strip()[:2000]
        if not question:
            raise HTTPException(400, "ask a question")

        def lines():
            for ev in run(tools, body.get("history") or [], question, bool(body.get("think"))):
                yield json.dumps(ev, default=str) + "\n"

        return StreamingResponse(lines(), media_type="application/x-ndjson")

    @app.post("/api/assistant/drafts/{did}/{verb}")
    async def assistant_draft(did: int, verb: str):
        """Confirm (send to the estate's orders) or discard an order the assistant drafted."""
        from datetime import datetime as _dt

        need_live()
        d = _assistant().drafts.get(did)
        if d is None or d["status"] != "draft":
            raise HTTPException(404, "no such draft (or already confirmed / discarded)")
        if verb == "discard":
            d["status"] = "discarded"
            return d
        if verb != "confirm":
            raise HTTPException(400, "confirm or discard")
        start = _dt.fromisoformat(f"{d['on_day']}T00:00:00+05:30") if d.get("on_day") else None
        try:
            c = await asyncio.to_thread(
                live.add_control,
                "order",
                d["params"],
                start,
                None,
                f"assistant draft #{did}: {d['reason']}",
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc
        d["status"], d["control"] = "confirmed", c
        return d

    # --- M7: what-if --------------------------------------------------------------------

    @app.get("/api/whatif")
    async def whatif_list():
        from coffwe.whatif import jobs

        return {"runs": await asyncio.to_thread(jobs.runs, db_url)}

    @app.post("/api/whatif")
    async def whatif_start(body: dict):
        """Try plans on copies of the estate: {plans: {name: [items]}, horizon, members}."""
        from coffwe.whatif import jobs

        need_live()
        try:
            rid = await asyncio.to_thread(jobs.start, db_url, live, body)
        except (KeyError, ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"id": rid}

    @app.get("/api/whatif/prices")
    async def whatif_prices():
        from coffwe.whatif import jobs

        return {"prices": await asyncio.to_thread(jobs.prices, db_url)}

    @app.put("/api/whatif/prices")
    async def whatif_set_prices(body: dict):
        from coffwe.whatif import jobs

        try:
            return {"prices": await asyncio.to_thread(jobs.set_prices, db_url, body)}
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/whatif/{rid}")
    async def whatif_get(rid: int):
        from coffwe.whatif import jobs

        r = await asyncio.to_thread(jobs.get, db_url, rid)
        if r is None:
            raise HTTPException(404, "no such what-if")
        return r

    @app.post("/api/whatif/{rid}/apply")
    async def whatif_apply(rid: int, body: dict):
        """Put one plan's changes on the live estate."""
        from coffwe.whatif import jobs

        need_live()
        try:
            return {"added": await asyncio.to_thread(jobs.apply, db_url, live, rid, body["plan"])}
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/twin/scouting")
    async def twin_scouting(days: int = 30):
        """Machine scouting graded against the answer key, and the per-plant twin (M8)."""
        from coffwe.twin.views import scouting_score

        now = await asyncio.to_thread(service.estate_now)
        return await asyncio.to_thread(scouting_score, db_url, now, min(max(days, 7), 120))

    @app.get("/api/twin/diagnosis")
    async def diagnosis_score():
        """The twin's sensor and station alerts graded against the live answer key."""
        from pathlib import Path

        from coffwe.twin.views import diagnosis_score as score

        now = await asyncio.to_thread(service.estate_now)
        labels = Path(__file__).resolve().parents[3] / "data" / "live" / "labels"
        return await asyncio.to_thread(score, db_url, labels, now)

    @app.get("/api/advisor")
    async def advisor():
        """Recommended actions from what the estate knows, as of today (twin side)."""
        from coffwe.twin.advisor import recommendations

        day = today()
        return {
            "day": day.isoformat(),
            "recommendations": await asyncio.to_thread(recommendations, db_url, day),
        }

    @app.post("/api/estate/controls")
    async def add_control(body: dict):
        need_live()
        start = body.get("start")
        try:
            return await asyncio.to_thread(
                live.add_control,
                body["kind"],
                body.get("params", {}),
                datetime.fromisoformat(start) if start else None,
                body.get("days"),
                body.get("note", ""),
            )
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/twin/alerts/{aid}/action")
    async def act_on_alert(aid: int, body: dict | None = None):
        """'Do it' on an alert: send its suggested order (or the one given) and mark the
        alert actioned, so it leaves the 'needs attention' list."""
        need_live()
        from coffwe.twin.views import act_on_alert as act

        try:
            return await asyncio.to_thread(act, db_url, live, aid, (body or {}).get("order"))
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/estate/controls/{cid}")
    async def cancel_control(cid: int):
        need_live()
        try:
            return await asyncio.to_thread(live.cancel_control, cid)
        except (KeyError, ValueError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/state")
    async def state():
        return JSONResponse(content=_jsonable(service.state))

    @app.get("/api/twin")
    async def twin():
        return app.state.run

    @app.get("/api/history/{sensor}")
    async def history(sensor: str, hours: float = 48):
        now = service.estate_now()
        start = now - timedelta(hours=hours)
        raw = timedelta(hours=hours) <= RAW_HISTORY_MAX

        def query():
            with psycopg.connect(db_url) as c:
                known = c.execute("SELECT id, unit FROM sensors WHERE code = %s", (sensor,))
                row = known.fetchone()
                if row is None:
                    return None
                sid, unit = row
                if raw:
                    rows = c.execute(
                        "SELECT measured_at, value, quality FROM sensor_readings"
                        " WHERE sensor_id = %s AND measured_at > %s AND measured_at <= %s"
                        " AND received_at <= %s ORDER BY measured_at",
                        (sid, start, now, now),
                    ).fetchall()
                else:
                    rows = c.execute(
                        "SELECT bucket, avg_value, 'ok' FROM sensor_readings_hourly"
                        " WHERE sensor_id = %s AND bucket > %s AND bucket <= %s ORDER BY bucket",
                        (sid, start, now),
                    ).fetchall()
                return unit, rows

        result = await asyncio.to_thread(query)
        if result is None:
            raise HTTPException(404, f"unknown sensor {sensor!r}")
        unit, rows = result
        return {
            "sensor": sensor,
            "unit": unit,
            "resolution": "raw" if raw else "hourly",
            "points": [{"t": t.isoformat(), "v": v, "q": q} for t, v, q in rows],
        }

    @app.get("/api/stream")
    async def stream(request: Request):
        async def events():
            last = None
            while not await request.is_disconnected():
                current = service.state.get("as_of")
                if current != last:
                    last = current
                    yield f"event: state\ndata: {to_json(service.state)}\n\n"
                else:
                    yield ": keep-alive\n\n"  # comment line: keeps proxies from timing out
                await asyncio.sleep(tick_s)

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    return app


def _jsonable(obj):
    import json

    return json.loads(to_json(obj))


def app_from_env() -> FastAPI:
    from dotenv import load_dotenv

    from coffwe.feed.ingest import psycopg_url

    load_dotenv()
    return create_app(psycopg_url(os.environ["DATABASE_URL"]))
