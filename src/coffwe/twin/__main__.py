"""Command line for the digital twin.

uv run python -m coffwe.twin build-world             # place every entity, store in Postgres
uv run python -m coffwe.twin serve [--port 8000]   # API + 3D web app, http://127.0.0.1:8000
uv run python -m coffwe.twin run                   # the twin's estimators (own process)
"""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m coffwe.twin")
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("serve", help="run the twin service, API and web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    sub.add_parser("build-world", help="place every pilot entity and store the layout")
    sub.add_parser("run", help="the twin's estimators: read Postgres, write twin_state")
    args = parser.parse_args()
    if args.command == "build-world":
        import os

        import psycopg
        from dotenv import load_dotenv

        from coffwe.feed.ingest import psycopg_url
        from coffwe.twin.worldstore import build_world

        load_dotenv()
        url = psycopg_url(os.environ["DATABASE_URL"])
        with psycopg.connect(url) as c:
            day = c.execute("SELECT estate_today()").fetchone()[0]
        print(f"placed {build_world(url, day):,} entities (workers as on {day})")
    elif args.command == "run":
        import os
        import signal
        import sys
        from pathlib import Path

        from dotenv import load_dotenv

        from coffwe.feed.ingest import psycopg_url
        from coffwe.twin.runner import TwinRunner

        load_dotenv()
        # M9: the checkpoint lives under the working folder, like every other state file. (Its
        # default was an absolute path into the repository, so a second estate -- the M9
        # validation run -- wrote its twin over the live estate's twin.)
        checkpoint = Path("data/twin/twin.pkl").resolve()
        # A stop (SIGTERM from the live service) exits cleanly, so the twin saves its state.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
        from coffwe.twin.progress import run

        run(TwinRunner(psycopg_url(os.environ["DATABASE_URL"]), checkpoint=checkpoint))
    elif args.command == "serve":
        import uvicorn

        uvicorn.run(
            "coffwe.twin.api:app_from_env",
            factory=True,
            host=args.host,
            port=args.port,
            log_level="info",
        )


if __name__ == "__main__":
    main()
