"""Fingerprints of a run's datasets: proof that a refactor changed nothing.

    uv run python -m coffwe.sim fingerprint --write   # after an *intended* physics change

The test suite compares the seed-42 season against tests/golden/; a mismatch means the
simulation's behaviour changed. If that was the point, re-record with --write and say
so in the commit.
"""

import hashlib
import json
from pathlib import Path

from coffwe.sim.truth import TruthStore

GOLDEN = Path(__file__).resolve().parents[3] / "tests" / "golden" / "sim_seed42_fingerprints.json"


def fingerprints(store: TruthStore) -> dict[str, dict]:
    out = {}
    for name in store.read_info().datasets:
        df = store.read(name)
        digest = hashlib.sha256(df.reset_index().to_csv(index=False).encode()).hexdigest()
        out[name] = {"rows": len(df), "sha256": digest}
    return out


def write_golden(store: TruthStore) -> None:
    GOLDEN.write_text(json.dumps(fingerprints(store), indent=1, sort_keys=True) + "\n")


def compare(store: TruthStore) -> list[str]:
    """Names of datasets that differ from the golden fingerprints (empty = identical)."""
    want = json.loads(GOLDEN.read_text())
    got = fingerprints(store)
    return sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
