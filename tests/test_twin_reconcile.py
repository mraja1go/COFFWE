"""Phase 4 M4d: reconciliation -- what the twin inferred, checked against your orders and
the estate's records; every order checked against the data."""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import psycopg
import pytest
from psycopg.types.json import Jsonb

from coffwe.twin.reconcile import reconcile_day

IST = ZoneInfo("Asia/Kolkata")
DAY = date(2026, 12, 2)


def t(hh, day=DAY):
    return datetime.combine(day, time(hh), tzinfo=IST)


@pytest.fixture
def day_of_evidence(db_run):
    """One day: two irrigations the probes saw (one you ordered), one water gain nobody
    can explain, a spray order done and one not, and the late-November mastitis."""
    from coffwe.feed.ingest import psycopg_url
    from tests.conftest import _test_db_url

    url = psycopg_url(_test_db_url())
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM twin_events")
        c.execute("DELETE FROM control_log")
        sensors = dict(c.execute("SELECT code, id FROM sensors").fetchall())
        c.execute(
            "DELETE FROM sensor_readings WHERE measured_at >= %s AND measured_at < %s",
            (t(0), t(0, DAY + timedelta(days=1))),
        )
        rows = []
        for k in range(96):
            at = t(0) + timedelta(minutes=15 * k)
            rows.append((sensors["WX-CORE-rainfall"], at, at, 0.0))
            level = 4.0 - (0.0 if at.hour < 6 else min(at.hour - 6, 6) * 0.01)  # pumps 06-12
            rows.append((sensors["RES-01-water_level"], at, at, level))
        c.cursor().executemany(
            "INSERT INTO sensor_readings (sensor_id, measured_at, received_at, value, quality,"
            " late, seq) VALUES (%s, %s, %s, %s, 'ok', false, 0)",
            rows,
        )
        for block, mm in (("B3", 24.0), ("B5", 22.0)):
            c.execute(
                "INSERT INTO twin_events (time, entity, kind, amount, unit) VALUES"
                " (%s, %s, 'water gain', %s, 'mm')",
                (t(9), f"block:{block}", mm),
            )
        c.execute(
            "INSERT INTO twin_events (time, entity, kind, amount, unit, status)"
            " VALUES (%s, 'animal:C02', 'milk drop', -2.0, 'L', 'open')",
            (t(0, date(2026, 11, 30)),),
        )
        orders = [
            (1, {"action": "irrigate", "block": "B3", "mm": 25}),
            (2, {"action": "spray", "block": "B4", "product": "beauveria"}),
            (3, {"action": "spray", "block": "B6", "product": "bordeaux"}),
        ]
        for cid, params in orders:
            c.execute(
                "INSERT INTO control_log (control_id, side, kind, params, start_at, created_at,"
                " status, result) VALUES (%s, 'manage', 'order', %s, %s, %s, 'done', '{}')",
                (cid, Jsonb(params), t(0), t(0)),
            )
        item = c.execute("SELECT id FROM inventory_items WHERE code = 'BEAUVERIA'").fetchone()[0]
        b4 = c.execute("SELECT id FROM blocks WHERE code = 'B4'").fetchone()[0]
        c.execute(
            "INSERT INTO inventory_movements (item_id, quantity, reason, occurred_at,"
            " block_id, notes) VALUES (%s, -4.0, 'used', %s, %s, 'beauveria')",
            (item, t(10), b4),
        )
    yield url
    with psycopg.connect(url) as c:
        c.execute("DELETE FROM control_log")
        c.execute("DELETE FROM twin_events")
        c.execute(
            "DELETE FROM inventory_movements WHERE notes = 'beauveria' AND occurred_at = %s",
            (t(10),),
        )


def test_inferences_and_orders_are_reconciled(day_of_evidence):
    with psycopg.connect(day_of_evidence) as c:
        summary = reconcile_day(c, DAY)
        c.commit()
        got = {
            (entity, kind): (status, detail)
            for entity, kind, status, detail in c.execute(
                "SELECT entity, kind, status, detail FROM twin_events"
            )
        }
    # B3: water arrived and you ordered it
    assert got[("block:B3", "water gain")][0] == "matched"
    # B5: water arrived, the reservoir fell, nobody ordered or logged it
    assert got[("block:B5", "water gain")][0] == "unrecorded"
    # the order to irrigate B3 was seen in the data
    assert got[("block:B3", "order check")][0] == "matched"
    # B4's Beauveria was drawn from the stores; B6's Bordeaux never was
    assert got[("block:B4", "order check")][0] == "matched"
    assert got[("block:B6", "order check")][0] == "not done"
    # C02's milk drop: her mastitis is in the health records
    status, detail = got[("animal:C02", "milk drop")]
    assert status == "matched" and "mastitis" in detail["note"]
    assert summary["not done"] == 1


def test_water_with_no_order_and_no_reservoir_draw_is_unexplained(day_of_evidence):
    with psycopg.connect(day_of_evidence) as c:
        c.execute(
            "UPDATE sensor_readings SET value = 4.0 WHERE sensor_id ="
            " (SELECT id FROM sensors WHERE code = 'RES-01-water_level')"
            " AND measured_at >= %s AND measured_at < %s",
            (t(0), t(23)),
        )
        reconcile_day(c, DAY)
        status, detail = c.execute(
            "SELECT status, detail FROM twin_events WHERE entity = 'block:B5'"
        ).fetchone()
    assert status == "unexplained" and "rain gauge" in detail["note"]
