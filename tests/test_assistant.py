"""The estate assistant: its read-only tools (on the test database) and its loop (with a
scripted stand-in for the language model -- the real model is scored by
`python -m coffwe.assistant eval`)."""

from types import SimpleNamespace

import psycopg
import pytest

from coffwe.assistant.tools import EstateTools


@pytest.fixture(scope="module")
def tools(db_run):
    from coffwe.feed.ingest import psycopg_url
    from tests.conftest import _test_db_url

    return EstateTools(psycopg_url(_test_db_url()))


@pytest.mark.parametrize(
    "sql",
    [
        "delete from plants",
        "select 1; drop table plants",
        "with x as (delete from plants returning *) select * from x",
        "update plants set status = 'x'",
        "create table t (a int)",
    ],
)
def test_only_read_only_selects_run(tools, sql):
    r = tools.call("query_sql", {"sql": sql})
    assert "error" in r


def test_the_database_connection_itself_is_read_only(tools):
    with tools._conn() as c, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        c.execute("CREATE TEMP TABLE t (a int)")


def test_a_select_returns_rows_and_says_where_they_come_from(tools):
    r = tools.call("query_sql", {"sql": "select count(*) n from plants"})
    assert r["rows"][0]["n"] == 44950 and r["source"] == "records"
    r = tools.call("query_sql", {"sql": "select count(*) n from plant_state"})
    assert r["source"] == "truth"


def test_overview_and_explanations(tools):
    o = tools.call("estate_overview", {})
    assert o["today"] and "workers_at_work_today" in o and "open_alerts" in o
    b = tools.call("explain_block", {"block": "b7"})
    assert b["block"]["shade_pct"] is not None and "rain_last_14_days_mm" in b
    h = tools.call("explain_hive", {"hive": "hv-5"})
    assert h["hive"] == "HV-05" and h["colonies"]


def test_compare_periods_matches_the_milk_book(tools):
    with tools._conn() as c:
        day, litres = c.execute(
            "SELECT milked_on, sum(litres)::float FROM milkings GROUP BY 1 ORDER BY 1 DESC LIMIT 1"
        ).fetchone()
        prev = c.execute(
            "SELECT sum(litres)::float FROM milkings WHERE milked_on = %s", (day.replace(day=1),)
        ).fetchone()[0]
    r = tools.call(
        "compare_periods",
        {"measure": "milk_l", "a_from": day.replace(day=1).isoformat(), "b_from": day.isoformat()},
    )
    assert r["b"]["value"] == pytest.approx(litres) and r["a"]["value"] == pytest.approx(prev)
    assert "error" in tools.call(
        "compare_periods", {"measure": "gold", "a_from": "2027-01-01", "b_from": "2027-01-02"}
    )


def test_a_plant_history_has_records_and_truth(tools):
    with tools._conn() as c:
        tag, event = c.execute(
            "SELECT tag, event FROM plant_events ORDER BY day DESC, id DESC LIMIT 1"
        ).fetchone()
    r = tools.call("plant_history", {"tag": tag})
    assert r["records"]["life"][-1]["event"] == event
    assert "truth" in r and "twin" in r


def test_draft_orders_are_only_drafts(tools):
    r = tools.call(
        "draft_order", {"action": "irrigate", "params": {"block": "B7", "mm": 25}, "reason": "dry"}
    )
    assert (
        r["draft"]["status"] == "draft"
        and tools.drafts[r["draft"]["id"]]["params"]["action"] == "irrigate"
    )


def test_the_loop_runs_tools_then_answers(tools, monkeypatch):
    import ollama

    from coffwe.assistant import agent

    replies = iter(
        [
            SimpleNamespace(
                message=SimpleNamespace(
                    content="",
                    thinking=None,
                    tool_calls=[
                        SimpleNamespace(
                            function=SimpleNamespace(
                                name="query_sql", arguments={"sql": "select count(*) n from plants"}
                            )
                        )
                    ],
                )
            ),
            SimpleNamespace(
                message=SimpleNamespace(
                    content="There are 44950 plants [records].", thinking=None, tool_calls=None
                )
            ),
        ]
    )
    seen = []

    class Fake:
        def __init__(self, host):
            pass

        def chat(self, **kw):
            seen.append(list(kw["messages"]))
            return next(replies)

    monkeypatch.setattr(ollama, "Client", Fake)
    events = list(agent.run(tools, [], "how many plants?"))
    assert [e["type"] for e in events] == ["step", "answer"]
    assert events[0]["result"]["rows"][0]["n"] == 44950 and "44950" in events[1]["text"]
    assert seen[1][-1]["role"] == "tool" and "44950" in seen[1][-1]["content"]
    assert (
        "Today on the estate is" in seen[0][0]["content"]
    )  # (the estate's calendar, not the real one)


def test_plant_inventory_for_a_block_and_the_estate(tools):
    with tools._conn() as c:
        coffee_b2 = c.execute(
            "SELECT count(*) FROM plants p JOIN blocks b ON b.id = p.block_id JOIN species s"
            " ON s.id = p.species_id WHERE b.code = 'B2' AND s.category = 'coffee'"
        ).fetchone()[0]
    b2 = tools.call("plant_inventory", {"block": "b2"})
    assert b2["by_category"]["coffee"]["planted_places"] == coffee_b2
    assert any(h.startswith("coffee:") for h in b2["headline"])
    estate = tools.call("plant_inventory", {})
    assert estate["all_plants"]["planted_places"] == 44950 and len(estate["per_block"]) == 10


def test_people_herd_stores_and_hives_tools(tools):
    w = tools.call("workers", {})
    assert w["workers_total"] == sum(r["total"] for r in w["by_role"].values())
    h = tools.call("herd", {})
    assert h["animals_in_herd"] > 0 and "milk_last_7_days_l" in h["animals"][0]
    s = tools.call("stores", {"item": "vermicompost"})
    assert [i["code"] for i in s["items"]] == ["VERMICOMPOST"]
    hv = tools.call("hives", {})
    assert hv["occupied"] + hv["empty"] == len(hv["hives"])


def test_invented_arguments_are_dropped_and_sql_errors_show_real_columns(tools):
    r = tools.call("blocks_summary", {"block": "B2"})
    assert "ignored" in r["note"] and r["blocks"]
    r = tools.call("query_sql", {"sql": "select count(*) from plants where block_id = 'B2'"})
    assert "block_id" in r["real_columns"]["plants"] and "blocks b ON b.id" in r["hint"]


def _reply(content="", calls=()):
    tc = [SimpleNamespace(function=SimpleNamespace(name=n, arguments=a)) for n, a in calls]
    return SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=None, tool_calls=tc or None)
    )


def test_the_loop_blocks_repeats_and_corrects_empty_replies(tools, monkeypatch):
    import ollama

    from coffwe.assistant import agent

    bad = ("query_sql", {"sql": "select nope from plants"})
    replies = iter(
        [_reply(calls=[bad]), _reply(calls=[bad]), _reply(""), _reply("Done: 3000 [records].")]
    )
    seen = []

    class Fake:
        def __init__(self, host):
            pass

        def chat(self, **kw):
            seen.append(list(kw["messages"]))
            return next(replies)

    monkeypatch.setattr(ollama, "Client", Fake)
    events = list(agent.run(tools, [], "how many?"))
    steps = [e for e in events if e["type"] == "step"]
    assert "already made exactly this call" in steps[1]["result"]["error"]  # (not run again)
    assert "reply was empty" in seen[3][-1]["content"]  # (told which tools exist)
    assert events[-1] == {"type": "answer", "text": "Done: 3000 [records].", "thinking": None}
