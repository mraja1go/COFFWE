# COFFWE — Coffee Estate Digital Twin

A learning playground, built from scratch, around a fully imaginary coffee estate called **COFFWE**: first a simulator plays the role of "the real estate," then a digital twin ingests a live feed from it, then a roster of specialized AI "brain" agents observe the twin and make decisions — routine ones autonomously, bigger ones with human approval, strategic ones only by a human.

The goal is hands-on depth across ML/DL, statistics, data engineering, agentic AI, LLM-powered apps, digital twins, IoT/networking, cloud, and professional software practices (testing, CI/CD, deployment, MLOps) — not just a finished app.

See **[docs/estate-concept.md](docs/estate-concept.md)** for the full, finalized estate: 70 acres, 10 blocks, Arabica/Robusta mix, native shade trees, livestock, processing, wildlife corridor, and the organic pest-management system. That document is the ground truth every later phase builds against.

## Roadmap

| # | Phase | Status |
|---|---|---|
| 0 | Foundations & setup (this repo, GCP free-tier account) | done |
| 1 | Estate data model (Postgres + Alembic, 23 tables) | done |
| 2 | Simulation engine (weather → soil → coffee → harvest, livestock, pests, machines) | done |
| 3 | Live feed (virtual sensors → MQTT → TimescaleDB, Pub/Sub bridge) | done |
| 4 | The living estate + its digital twin (virtual 3D world, entity tracking, live simulation under your control, physics + ML analytics) | in progress |
| 5 | AI brains v1 (rule-based) | planned |
| 6 | AI brains v2 (ML/stats) | planned |
| 7 | AI brains v3 (LLM/agentic) | planned |
| 8 | Closed loop + human-in-the-loop governance | planned |
| 9 | Productionization (tests, CI/CD, Terraform, GCP) | planned |
| 10 | Optimization & ongoing learning | planned |

## Stack

Python end-to-end, managed with [uv](https://docs.astral.sh/uv/). Google Cloud (always-free tier only) once Phase 3 needs a live feed. Linting/formatting via `ruff`, tests via `pytest`, git hooks via `pre-commit`.

## Getting started

```bash
uv sync              # install dependencies into .venv
uv run pytest        # run the test suite
uv run pre-commit install   # wire up git hooks (ruff + basic hygiene) once per clone
```

Database (local PostgreSQL 18 + TimescaleDB via Homebrew, `DATABASE_URL` in `.env`, see `.env.example`):

```bash
uv run alembic upgrade head      # create / migrate the schema
uv run python -m coffwe.seed     # load the estate's baseline data
```

Simulator:

```bash
uv run python -m coffwe.sim run            # one season -> Parquet ground truth in data/sim/
uv run python -m coffwe.sim run --db       # ...and write its events into Postgres
uv run python -m coffwe.sim run --no-ipm   # counterfactual: no pest management
uv run python -m coffwe.sim report         # regenerate docs/phase2-report.md
uv run python -m coffwe.sim validate-weather   # regenerate docs/weather-validation.md
```

Live feed (Mosquitto via Homebrew):

```bash
uv run python -m coffwe.feed broker setup   # passwords into .env, config into data/mosquitto/
uv run python -m coffwe.feed broker start   # run the broker (leave it running)
uv run python -m coffwe.feed observe        # virtual sensors -> observed feed for the latest run
uv run python -m coffwe.feed ingest       # MQTT -> TimescaleDB (leave it running)
uv run python -m coffwe.feed run --speed 3600 --hours 24   # replay through MQTT
uv run python -m coffwe.feed clock --speed 60   # or --pause / --resume, while it runs
uv run python -m coffwe.feed validate   # full replay -> docs/phase3-report.md (~6 min)
uv run python -m coffwe.feed bridge --dry-run   # MQTT -> GCP Pub/Sub, counting only
uv run python -m coffwe.feed bridge             # the real thing (5 GiB/month guard)
uv run python -m coffwe.feed bridge-check       # pull a few envelopes back
```

The living estate and its digital twin (3D web app, live sensors, your controls):

```bash
uv run python -m coffwe.live run           # http://127.0.0.1:8000 (resumes; first run simulates 2026 to today)
uv run python -m coffwe.live run --speed 3600   # an estate hour per second (or use the header controls)
uv run python -m coffwe.live run --fresh   # start the estate over
# In the twin: PEOPLE in the navigator (each worker's day, live); Movement: truth vs tracked
# 🧠 Twin: estimates scored against the truth, alerts (sensors, stations, blocks, cows, hives,
#   machines, stores), the stores, and the reconciliation log; Nature -> Break a sensor to test it
#   Forecasts (the M6 models, every night) and the Scoreboard (forecasts vs what happened)
# 🧑‍🌾 Manage -> What-if: try a plan on copies of the estate across 20 weathers before applying it
# Manage -> Policies -> Scouting by: people / machines / both (a drone and a rover look at every bush)
uv run python -m coffwe.twin run           # the twin's estimators alone (coffwe.live run starts them)
uv run python -m coffwe.sim fingerprint    # has the simulation's behaviour changed?
```

Classical ML (Phase 4 M6): models trained on 30 simulated seasons, tested on seeds they never saw.

```bash
uv run python -m coffwe.ml factory     # simulate 30 varied seasons -> data/ml/datasets (~6 min)
uv run python -m coffwe.ml train       # fit each baseline -> linear -> forest -> boosting ladder
uv run python -m coffwe.ml report      # regenerate docs/phase4-m6-report.md
```

It starts Mosquitto and ingestion itself when needed. In the app: 🌦 Nature (weather, climate, pests — the simulator) and 🧑‍🌾 Manage (advisor, policies, fertilizer calendar, orders — the estate's management).

## Task autonomy

- **Built without asking each time:** code, tests, docs, synthetic data, routine refactors — anything inside an already-agreed phase.
- **Needs a decision from the estate owner:** estate-design facts, phase/architecture approvals, each AI brain's guardrail thresholds, ambiguous data labeling.
- **Only the estate owner can do:** own the GCP account and billing, run interactive cloud-auth logins, approve anything that could cost money, give final sign-off on a milestone.
