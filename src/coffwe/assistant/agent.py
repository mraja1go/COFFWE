"""The estate assistant: a local language model (Qwen3 8B, through Ollama) that answers
anything about the estate by calling read-only tools -- and drafts orders for you to confirm.

It sits above the estate's other "brains" (the twin's filters, its sensor diagnosis and
alerts, the ML forecasts, the what-if planner): it can read all of their outputs as well as
the raw records and, labelled, the simulator's truth.

The loop: the model reads the question (with today's date and a guide to the data), asks
for tools; each tool runs here and its result goes back; until it answers. Every step is
yielded as an event, so the app can show the working.
"""

import json
import os
import re
from collections.abc import Iterator

from coffwe.assistant.tools import JOINS, EstateTools, estate_now, table_guide

MODEL = os.environ.get("COFFWE_ASSISTANT_MODEL", "qwen3:8b")
HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
MAX_STEPS = 10
RESULT_CHARS = (
    6000  # (a tool result is cut to this before the model reads it: a small model's memory)
)
# temperature 0 + a fixed seed: the same question gets the same answer
OPTIONS = {"num_ctx": 16384, "temperature": 0, "seed": 7}

SYSTEM = """You are the COFFWE estate assistant: the one place to ask anything about a 70-acre
coffee estate in the Western Ghats (Karnataka) -- its blocks, plants, workers, cattle, hives,
machines, weather, stores, harvest, sensors -- and about the AI that runs alongside it (the
digital twin, its alerts and forecasts, the ML models, the per-plant twin, the scouting
drone and rover). "Today", "yesterday", "this month" mean the estate's calendar (given at
the end), never the real one.

How to work:
- For anything about today or now (workers, milk, weather, alerts, dead plants), call
  estate_overview first.
- Use the tools for every fact. Never invent a number, a date or a name; if the tools don't
  have it, say so.
- For "why" questions about a block or a hive use explain_block / explain_hive first. For
  anything else, query_sql with the guide below (describe_tables if unsure of columns).
- Pick the tool made for the topic: plants (how many, which species, dead, causes) ->
  plant_inventory (no block = whole estate); people -> workers; cattle and milk per cow ->
  herd; stock -> stores; machines -> machines; a block's water or health, and any "why" about
  a block -> explain_block; one hive -> explain_hive; which hive / all hives -> hives;
  comparing blocks -> blocks_summary.
- Only call the tools listed. There is no tool named after a table: for anything else, use
  query_sql.
- For comparisons of milk, rain, picking, honey, workers or alerts between two days or
  periods, use compare_periods. For "which block has the most ..." use blocks_summary; for
  machines (broken, last failure) use machines. estate_overview has today's headline numbers
  under plain names -- use them as they are.
- Prefer these tools to writing SQL; write SQL only when no tool has the answer.
- If a tool returns an error, read it (database errors show the real columns), fix the call
  and try again -- never repeat the same call. Never give a tool's error to the user as the
  answer. Don't say what you are going to do: do it (call the tool).
- Before answering, check every part of the question has evidence from a tool. If a part
  doesn't (e.g. "what killed them" after you only found how many died), call another tool
  first. Never guess a cause from a different measure: a rust chance or a soil reading is
  not a cause of death; causes of death are recorded (plant_inventory deaths_so_far_by_cause).
- Report the numbers the tools give. Never work out a number they didn't give (no
  subtracting, no "inferred" figures), and never fill in parts a tool says are "none".
- Don't check things one by one (hive by hive, block by block): use the tool that lists them all.
- For "why", give the cause the tools state (a diagnosis, the rain record, missing
  irrigation), not a restatement of the symptom ("it is dry because the soil is drying").
- Read the question carefully: "coffee plants" are Arabica and Robusta only; say whether a
  count is planted places or living plants when they differ.
- Say where each fact comes from, in brackets: [records] what the estate knows (registers,
  sensors, scouting), [twin] what the twin estimates or forecasts, [truth] the simulator's
  answer key (only because this estate is simulated).
- To suggest an action, call draft_order. It only drafts; the user confirms it. Never say an
  order was sent.
- Answer briefly and concretely: the numbers first, then the reason. Use the estate's units
  (kg, litres, mm, degC, m3/m3).

SQL (PostgreSQL). Plant tags look like B4-AR-00012 (block-species-number), so
`tag LIKE 'B1-%'` is block B1. Milk per day = sum of milkings.litres by milked_on. Never look
past today.
{joins}

Tables (with their real columns):
{guide}

Today on the estate is {today} ({weekday}), {time} IST.
"""


def system_prompt(tools: EstateTools) -> str:
    import psycopg

    with psycopg.connect(tools.db_url) as c:
        now = estate_now(c)
    return SYSTEM.format(
        today=now.date().isoformat(),
        weekday=now.strftime("%A"),
        time=now.strftime("%H:%M"),
        joins=JOINS,
        guide=table_guide(tools.db_url),
    )


def run(
    tools: EstateTools, history: list[dict], question: str, think: bool = False
) -> Iterator[dict]:
    """Answer one question. history: earlier turns [{role, content}]. Yields events:
    {"type": "step", "tool", "args", "result"} ... then {"type": "answer", "text"} (or
    {"type": "error", "text"}); and {"type": "draft", "draft"} when it drafts an order."""
    import ollama

    client = ollama.Client(host=HOST)
    messages = [{"role": "system", "content": system_prompt(tools)}]
    messages += [m for m in history if m.get("role") in ("user", "assistant") and m.get("content")][
        -8:
    ]
    messages.append({"role": "user", "content": question})
    specs = tools.specs()
    failed: dict[str, int] = {}  # (calls that errored, to stop the model repeating one)
    for step in range(MAX_STEPS):
        try:
            r = client.chat(
                model=MODEL, messages=messages, tools=specs, think=think, options=OPTIONS
            )
        except Exception as e:  # (Ollama not running, model missing...)
            yield {
                "type": "error",
                "text": f"the local model isn't answering ({type(e).__name__}: {e})",
            }
            return
        msg = r.message
        calls = msg.tool_calls or []
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": calls})
        if not calls and not (msg.content or "").strip() and step < MAX_STEPS - 1:
            # (an empty reply: usually a call to a tool that doesn't exist, which Ollama drops)
            names = ", ".join(t["function"]["name"] for t in specs)
            messages.append(
                {
                    "role": "user",
                    "content": f"Your reply was empty -- probably a call to a tool that "
                    f"doesn't exist. The only tools are: {names}. "
                    "Call one of them (or query_sql), then answer.",
                }
            )
            continue
        if not calls and _announces_a_step(msg.content or "") and step < MAX_STEPS - 1:
            # (small models sometimes say "let me query..." and stop: tell it to go ahead)
            messages.append(
                {
                    "role": "user",
                    "content": "Go ahead: call the tool now, then answer the question.",
                }
            )
            continue
        if not calls:
            yield {
                "type": "answer",
                "text": (msg.content or "").strip(),
                "thinking": getattr(msg, "thinking", None),
            }
            return
        for call in calls:
            name, args = call.function.name, dict(call.function.arguments or {})
            key = name + json.dumps(args, sort_keys=True, default=str)
            if key in failed:
                result = {
                    "error": "you already made exactly this call and it failed -- change it "
                    "(see the earlier error) or use another tool"
                }
            else:
                result = tools.call(name, args)
                if isinstance(result, dict) and "error" in result:
                    failed[key] = step
            text = json.dumps(result, default=str)
            if len(text) > RESULT_CHARS:
                text = (
                    text[:RESULT_CHARS] + ' ... (cut: ask a narrower question or query fewer rows)"'
                )
            yield {"type": "step", "tool": name, "args": args, "result": result}
            if name == "draft_order" and "draft" in result:
                yield {"type": "draft", "draft": result["draft"]}
            messages.append({"role": "tool", "content": text, "tool_name": name})
    # Out of steps: one last call without tools -- answer from what was found, or say so.
    messages.append(
        {
            "role": "user",
            "content": "No more tool calls. Answer the question now from what "
            "the tools returned. If you didn't find the answer, say plainly that you couldn't.",
        }
    )
    try:
        r = client.chat(model=MODEL, messages=messages, think=think, options=OPTIONS)
        text = (r.message.content or "").strip()
    except Exception as e:
        text = f"(the local model failed: {e})"
    if not text or _announces_a_step(text):
        yield {
            "type": "error",
            "text": f"I couldn't find the answer in {MAX_STEPS} steps -- try asking more narrowly",
        }
    else:
        yield {"type": "answer", "text": text, "thinking": None}


_STEP = re.compile(
    r"\b(let me|i'll|i will|i need to|i should|let's)\b.{0,40}"
    r"\b(try|query|check|call|use|look|find|run|fetch|describe|get|count|search|retrieve)\b[^.:]*[.!:]?\s*$",
    re.I,
)


def _announces_a_step(text: str) -> bool:
    """The reply ends by promising to look something up (and so didn't answer)."""
    tail = re.split(r"(?<=[.!?])\s+", text.strip())[-2:]
    return bool(_STEP.search(" ".join(tail)))


def status() -> dict:
    """Is the local model there?"""
    import ollama

    try:
        names = [m.model for m in ollama.Client(host=HOST).list().models]
    except Exception as e:
        return {"ok": False, "model": MODEL, "why": f"Ollama isn't running ({type(e).__name__})"}
    ok = any(n == MODEL or n.startswith(MODEL + ":") or n.split(":")[0] == MODEL for n in names)
    return {
        "ok": ok,
        "model": MODEL,
        "why": None if ok else f"model {MODEL} not pulled (ollama pull {MODEL})",
    }
