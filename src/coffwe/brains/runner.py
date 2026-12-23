"""The brains as their own service: `python -m coffwe.brains run`.

A separate process, like the twin: it reads only the database and acts only through the live
estate's API (the same front door, and the same checks, as your own orders). Each estate
evening at NIGHTLY_HOUR it plans tomorrow: the orchestrator runs every brain that is on, and
what may go ahead is sent; the rest waits in the Inbox.
"""

import json
import os
import time
import urllib.request
from datetime import timedelta

import psycopg

from coffwe.brains import all_brains
from coffwe.brains.core import Proposal
from coffwe.brains.orchestrator import run
from coffwe.brains.situation import IST

NIGHTLY_HOUR = 19  # the evening plan for tomorrow (the simulator runs ~2 h ahead: orders for
# tomorrow must be in before it gets there)
POLL_S = float(os.environ.get("COFFWE_POLL_S", 1.0))  # (the stepped clock: 0.05)


def due_evening(t):
    """The evening plan due at estate time t: today's from 19:00, yesterday's before."""
    return t.date() if t.hour >= NIGHTLY_HOUR else t.date() - timedelta(days=1)


def api_send(api_url: str):
    """Send a proposal to the live estate as an order; returns the control it became."""

    def send(p: Proposal) -> dict:
        body = {
            "kind": "order",
            "params": p.params,
            "start": p.start.isoformat(),
            "note": f"{p.brain} brain · {p.rule}: {p.title}"[:200],
        }
        req = urllib.request.Request(
            f"{api_url}/api/estate/controls",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            raise ValueError(json.loads(e.read() or b"{}").get("detail", str(e))) from e

    return send


def api_ready(api_url: str):
    """Tell the live estate a brain is (or is no longer) ready to take over its area."""

    def set_ready(brain: str, ready: bool, why: str) -> None:
        body = {
            "kind": "policy",
            "params": {f"brain_{brain}_ready": ready},
            "note": f"{brain} brain {'ready to take over' if ready else 'not ready'}: {why}"[:200],
        }
        req = urllib.request.Request(
            f"{api_url}/api/estate/controls",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()

    return set_ready


class BrainsRunner:
    def __init__(self, db_url: str, api_url: str) -> None:
        self.db_url, self.send, self.set_ready = db_url, api_send(api_url), api_ready(api_url)
        self.brains = all_brains()

    def last_nightly(self, c: psycopg.Connection):
        """The evening the last plan was for. (A plan made in the morning -- the brains just
        started -- is last evening's catch-up, not tonight's: tonight's still comes at 19:00.)"""
        r = c.execute("SELECT max(at) FROM brain_runs WHERE kind = 'nightly'").fetchone()[0]
        return None if r is None else due_evening(r.astimezone(IST))

    def tick(self) -> dict | None:
        with psycopg.connect(self.db_url) as c:
            now = c.execute("SELECT estate_now()").fetchone()[0].astimezone(IST)
            due_day = due_evening(now)
            last = self.last_nightly(c)
            if last is not None and last >= due_day:
                return None
            return run(c, now, self.brains, self.send, kind="nightly", set_ready=self.set_ready)

    def run_forever(self) -> None:
        print(
            f"brains: {', '.join(b.name for b in self.brains)}; nightly plan at {NIGHTLY_HOUR}:00",
            flush=True,
        )
        while True:
            try:
                s = self.tick()
                if s:
                    print(f"brains: nightly plan: {s}", flush=True)
            except Exception as e:  # (a bad night mustn't stop the service)
                print(f"brains: error: {type(e).__name__}: {e}", flush=True)
                time.sleep(10)
            time.sleep(POLL_S)


def main() -> None:
    from dotenv import load_dotenv

    from coffwe.feed.ingest import psycopg_url

    load_dotenv()
    BrainsRunner(
        psycopg_url(os.environ["DATABASE_URL"]),
        os.environ.get("COFFWE_API_URL", "http://127.0.0.1:8000"),
    ).run_forever()
