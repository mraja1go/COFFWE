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

A background task ticks the twin once a (real) second; every endpoint answers "as of"
the estate clock, never the wall clock.
"""

import asyncio
import os
from contextlib import asynccontextmanager
from datetime import timedelta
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
RAW_HISTORY_MAX = timedelta(days=4)  # beyond this, serve the hourly rollup


def create_app(db_url: str, tick_s: float = TICK_S) -> FastAPI:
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

        task = asyncio.create_task(loop())
        yield
        task.cancel()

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

    def live():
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
        got = await asyncio.to_thread(entity_detail, db_url, key, live())
        if got is None:
            raise HTTPException(404, f"unknown entity {key!r}")
        got["health"] = await asyncio.to_thread(entity_health, db_url, key, today())
        return got

    @app.get("/api/area/{code}")
    async def area(code: str):
        out = area_detail(code, live())
        if out.get("name"):  # a block: how its plants are doing, in both views
            out["plant_status"] = await asyncio.to_thread(area_counts, db_url, code, today())
        return out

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
