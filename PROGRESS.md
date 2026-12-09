# Progress checkpoint — 2026-12-02 (Phase 4 M3 built, not yet committed)

Read this first when resuming in a new terminal/session. For the big picture see `README.md`; for the full original roadmap see `docs/plan-phase-0.md`; for the estate itself see `docs/estate-concept.md`.

## Done

**Phase 0 — complete**
- Git repo initialized, pushed to `github.com/mraja1go/COFFWE` (`main` branch).
- Python project scaffolded with `uv` (src-layout `coffwe` package), `pytest` + `ruff` + `pre-commit` all wired and passing.
- Git commit signing fixed (GPG key generated for `Raja <35078189+mraja1go@users.noreply.github.com>`, no passphrase).
- `docs/estate-concept.md` — the finalized COFFWE estate (70 ac, 10 blocks, 15,050 Arabica / 15,050 Robusta, full species/livestock/processing/corridor/pest-system detail). This is the ground truth for everything downstream.
- GCP project `coffwe-estate-dt` created, billing linked, budget alert active ($1 SGD, fires at 50/90/100%). (Correction 2026-11-27: Google had enabled its default API set on the new project — BigQuery, Logging, Monitoring etc. — which costs nothing unless used. Pub/Sub was added in Phase 3 M5, see below.)
- Two design artifacts saved locally under `docs/artifacts/` (originals were Claude-published artifacts, now preserved as plain HTML — open either directly in a browser):
  - `estate-concept-sketch.html` — the visual estate map/sketch.
  - `system-architecture.html` — the full 12-layer system architecture + tool choices for every phase.

**Phase 1 — in progress (estate data model)**
- Architecture decision made: **native PostgreSQL via Homebrew** for now (not Docker — Docker is deliberately deferred to Phase 9), **Alembic** for migrations from day one (not plain `create_all()`).
- Dependencies added to `pyproject.toml`/`uv.lock`: `sqlalchemy`, `alembic`, `psycopg[binary]`, `python-dotenv`.
- `.gitignore` fixed: `.env.*` was accidentally also matching `.env.example`; added `!.env.example` so the template file can actually be committed.

**Phase 1 pipeline — done (2026-11-23)**
- Postgres 17 (Homebrew) running; database `coffwe_dev` created.
- `.env` (gitignored, real URL) + `.env.example` (committed template).
- `src/coffwe/db/base.py` — `Base` with constraint naming convention, `engine`, `SessionLocal`.
- `src/coffwe/db/models.py` — placeholder `Block` (id, code, name, area_acres).
- Alembic initialized in top-level `migrations/`; `env.py` reads `DATABASE_URL` from `.env` and targets `Base.metadata`. `alembic.ini` keeps the dummy URL on purpose.
- First revision `c70373fc9f50` ("create blocks table") applied; `downgrade base` ↔ `upgrade head` round-trip verified; `alembic check` clean.
- `alembic.ini` post-write hooks run `ruff check --fix` + `ruff format` on every new revision automatically.

**Phase 1 estate core — done (2026-11-24)**
- `src/coffwe/estate_data.py` — the estate concept as pure Python data (blocks, 25 species, shade-tree weights, tag generator). No DB dependency; `tests/test_estate_data.py` checks every total against the concept doc.
- `src/coffwe/db/models.py` — real `Block` (elevation range, slope, soil, shade %, buffer acres, notes), `Species` (code, names, category), `Plant` (tag, block, species, sequence, status). Enums are VARCHAR + CHECK, not native Postgres ENUMs (easier to alter later).
- Revision `dfcbd96746b4` — CHECK constraints on the existing `blocks` table were **added by hand** (autogenerate can't detect them). Round-trip from `base` verified.
- `uv run python -m coffwe.seed` — truncates and reloads 10 blocks / 25 species / 44,950 plants in ~1.5 s; idempotent.
- Tag format changed to `B3-RB-00147` (estate-concept v1.1).
- Caveat: `downgrade -1` then `upgrade head` fails while blocks has rows (new NOT NULL columns). Recover with `alembic downgrade base && alembic upgrade head && python -m coffwe.seed`.

**Phase 1 full schema — done (2026-11-24). Phase 1 complete.**
- 13 tables across 9 migrations (one per table group, each reviewed): `sites` → `workers` → `assets` → `sensor_stations` + `sensors` → `livestock_groups` → `inventory_items` + `inventory_movements` → `harvest_batches` + `harvest_picks`.
- Decisions: a `sites` table is the single "where" for everything; every person is a `workers` row (15 permanent + 45 seasonal); inventory is an append-only ledger (stock = SUM of movements; sign enforced per reason); sensors are stations → per-measurement sensors with valid physical ranges; harvest batch = one crop × block × day, with per-picker `harvest_picks`.
- The lab is the **Estate Lab** — all-purpose (fertilizer prep, soil testing, research), not a soil lab.
- Seed now loads all baseline data (23 sites, 60 workers, 41 assets, 18 stations / 65 sensors, 3 livestock groups, 23 inventory items + opening balances) in ~1.8 s. Harvest tables are seeded empty — events are the simulator's job.
- Verified: constraints reject 7 kinds of bad rows; a sample harvest + compost-usage scenario queries correctly; all 9 migrations round-trip `base` ↔ `head`; 27 tests pass.
- Concept numbers chosen for these tables are recorded in `docs/estate-concept.md` v1.2 ("Resources & sites").
- Known app-level rule (not a DB constraint): harvest batches should only reference crop species, not shade trees.

**Phase 1 addition — livestock detail (2026-11-24)**
- 3 more migrations (12 total): `ab8513646969` cattle, `8f7a93e1bf21` bees, `d4660c7330ef` livestock-group counts. 22 tables + 1 view.
- **Cattle:** `cattle` (individuals; `dam_id`/`sire_id` self-reference = family tree), `cattle_health_events` (checkups w/ weight/BCS/temp, vaccinations w/ next-due, deworming, illness, treatment), `cattle_breeding_events` (heat, mating w/ sire, pregnancy check, calving w/ calf, dry-off), `milkings` (per cow per morning/evening). Mixed herd (Malnad Gidda + Jersey cross), estate bull Bhima (C01).
- **Bees:** `hives` (Newton box: fence position, frames, supers), `bee_colonies` (occupancy, absconding/collapse), `queens` (reigns), `nectar_flows` (seasons), `honey_harvests`. Native *Apis cerana indica*. `hive_overview` **view** gives hive age, occupancy, queen age, harvest-cycle length.
- `livestock_groups.head_count` now only for poultry; cattle/bee counts derive from individual rows (data migration both ways — the downgrade rebuilds counts from `cattle`/`hives`).
- Lessons this round: autogenerate put everything in one revision → split by hand; data migrations need ordering care (the count change sits *on top* so its downgrade can still see both tables); views are hand-written (`op.execute`); partial unique indexes enforce "one living colony per box" / "one reigning queen per colony".
- Verified: 11 new constraint probes rejected; family-tree recursive query, herd status, hive durations, per-flow honey all query correctly; all 12 migrations round-trip; 39 tests pass.
- Caveat: `hive_overview` uses `CURRENT_DATE` (real clock); the simulator may need an as-of date.
- Detail recorded in `docs/estate-concept.md` v1.3 ("Cattle herd", "Apiary").

**Phase 2 — simulation engine: in progress.** Plan: `docs/plan-phase-2.md` (decisions: hourly physics / daily biology; synthetic weather validated against real; Parquet ground truth in `data/sim/<run_id>/`, events in Postgres; coffee chain first; physics spin-up from 2026-01-01, events from 2026-11-25).

**M1 — engine skeleton + weather: done (2026-11-25)**
- `src/coffwe/sim/`: `climate.py` (all parameters), `weather.py` (Markov-chain rain occurrence, gamma amounts, yearly monsoon strength, AR(1) temperature, cosine diurnal curve, solar geometry, consistent RH/wind/pressure), `rng.py` (per-subsystem seeded streams), `truth.py` (Parquet store, partitioned by year/month), `engine.py`, `validation.py`, CLI `__main__.py`.
- `uv run python -m coffwe.sim run` — a year of hourly weather in ~0.1 s; `uv run python -m coffwe.sim validate-weather` — downloads 10 years of real reanalysis (cached in `data/reference/`) and writes `docs/weather-validation.md`.
- Calibration v2 after validation: mean-preserving interpolation (plain interpolation shaved the monsoon peak ~5%), centred wet-day humidity, monthly clearness, more transition-month persistence, yearly monsoon-strength factor (fixed too-small year-to-year variability).
- Hypothesis found a real bug: the monsoon factor could shrink a wet day below 1 mm; now it scales only the excess.
- 52 tests pass (property tests for physical limits, rain conservation, determinism; 30-year climate statistics).

**M2 — soil water balance + block microclimate: done (2026-11-25)**
- `src/coffwe/sim/soil.py`: hourly bucket model for all 10 blocks at once — canopy interception (shade holds more), infiltration vs runoff (soil Ksat, halved on steep slopes), Priestley–Taylor ET with FAO-56 water-stress coefficient, drainage above field capacity. Soil properties per soil type in `SOIL_TYPES`.
- Block microclimate: lapse-rate + shade cooling air temperature, RH recomputed from constant vapour pressure, lagged soil temperature, leaf wetness (rain-wet canopy or dew at high RH). Column names match the field-station sensor measurements for Phase 3.
- Engine now has a real hourly loop; writes `block_hourly` (87,600 rows/yr) beside `weather_hourly`. A year runs in ~0.6 s. Irrigation is a `step(..., irrigation=)` hook, unused until the blossom/dry-season irrigation logic (M3) and Phase 8 valves.
- Year 1 (seed 42): ET0 1,551 mm; shaded blocks ET ~950–980 mm; thin rocky B5/B9 lose ~43% of rain to runoff and hit wilting point by March; open-sun B10 ~20% fewer leaf-wet hours than shaded B8.
- Tests: exact water conservation and physical bounds under random weather (Hypothesis); shade/slope/lapse effects; analytic cloudburst steady state. 63 tests pass.

**M3 — coffee phenology & yield: done (2026-11-25)**
- `src/coffwe/sim/coffee.py`: per (block, variety) unit, daily — bud dormancy (30 dry days since 1 Dec), blossom showers (AR ≥20 mm, RB ≥25 mm over 2 days, window 20 Jan–15 May) opening 75% of remaining buds as a *cohort* 9 days later, fruit set from water stress in the 21 days after opening (floor 0.65) and Robusta pollination rain penalty, fill from stress on days 60–150, ripening by degree-days >10 °C (AR 3,130, RB 3,460, spread 5%), ripe pool 12 days → over-ripe 10 days → fallen.
- `src/coffwe/sim/management.py`: `BaselineManagement` = the estate manager until the AI brains take over — blossom irrigation (Robusta blocks 20 Feb, Arabica 10 Mar) if showers failed, backing irrigation 18 days later if no ≥10 mm rain. Uses the soil model's irrigation hook.
- Engine is now a day loop (management → 24 soil hours → daily coffee). Default run is 1 Jan 2026 → 31 Mar 2027 (455 days, ~2 s) to cover the full 2026-27 harvest. New datasets: `coffee_daily`, `coffee_blossoms`, `irrigation_log`.
- Calibrated to the Karnataka calendar: Arabica peaks mid-Dec (high B8/B9 ~20 Jan), Robusta ~10–30 Jan, tails into early Mar; seed 42 gives ~83 t fresh cherry (~2.3–3.6 kg/plant; open-sun B10 highest).
- Nothing picks yet (M4), so every ripe cherry eventually falls in this milestone.
- 78 tests pass (blossom rules, bud-share bounds via Hypothesis, crop conservation, fall timing, warmth/stress/pollination effects, manager behaviour, end-to-end harvest calendar).

**M4 — harvest & processing → Postgres: done (2026-11-25)**
- `src/coffwe/sim/harvest.py`: seasonal pickers (1 Nov–28 Feb, ~90% attendance, no Sundays/heavy rain) then the 5 permanent field workers for the March tail; pick rate by variety (AR 45 / RB 60 kg/day), slope, ripe load per plant and personal skill; `CoffeeModel.pick` strips ripe + over-ripe proportionally. One batch per (block, variety, day); receiving weight 0.5–2% under field weights. Washed (AR): processing → 2 days → drying (8 good-day credits) → stored, outturn 20%; natural (RB): drying (14 credits), outturn 42%. Rain/cloud slow drying. Dispatch on the 1st/15th; bags issued per dispatch lot; daily pulper diesel + lorry trips.
- `management.py`: `plan_picking` (crews to the units with the most ripe/over-ripe, largest-remainder when short-handed) and `reorder` (top up below reorder level).
- `src/coffwe/sim/db.py` + `run --db`: reseeds Postgres, then writes `harvest_batches`, `harvest_picks`, `inventory_movements` for days ≥ 25 Nov 2026 (code → id translation in one place).
- Seed 42: ~80 of 83 t picked (Jan peak ~35 kg/picker-day), ~950 batches / 3,250 picks / 121 ledger lines in Postgres; ~412 jute bags, 1 diesel reorder.
- **Test database `coffwe_test`** (local, migrated to head) — the Postgres integration test writes there, never to `coffwe_dev`. Re-migrate it after new migrations: `DATABASE_URL=postgresql+psycopg://raja@localhost:5432/coffwe_test uv run alembic upgrade head`.
- 92 tests pass (crop accounting, picking rules, who-picks-when, batch weights, processing times/outturns, status/date consistency, ledger signs & non-negative stock, bag counts, determinism, Postgres write).

**M5 — livestock: done (2026-11-25)**
- `src/coffwe/sim/livestock.py`: starts from the seeded history on 25 Nov (no spin-up) — lactating Kaveri/Tunga/Gowri, pregnant Ganga/Lakshmi, cycling heifers, vaccine due dates, 23 live colonies, queens, empty HV-22.
- Cattle: Wood's lactation curve (MG peak ~3 L/d, JX ~11 L/d at day ~50–57), twice-daily milkings (55/45), fat by breed and stage; 21-day heats, 80% detection, Bhima serves eligible cows (60 d postpartum / heifers ≥450 d), re-served on return to heat, pregnancy check at 60 d, dry-off 60 d before calving or at end of lactation, calving creates a new calf (dam + sire linked), rare abortion; vaccinations on due dates (calves join at 120 d), brucellosis for female calves, quarterly deworming, monthly weigh-ins (calves grow), mastitis with milk withdrawal, occasional other illness.
- Bees: colony strength (frames) and honey stores driven by nectar flows, rain (no foraging) and **the simulated coffee bloom** (coffee flow boosted while flowers are open); absconding (likelier when weak), sacbrood collapse (Jan–Apr), queen supersedure; keeper harvests on Saturdays when stores ≥1.8 kg (≥30 days apart) and re-stocks long-empty boxes by splitting a ≥5-frame colony during a flow.
- `db.write_livestock`: inserts calves, health/breeding events, milkings, honey harvests, new colonies/queens; **updates** seeded colonies/queens that ended (no duplicates); keeps `hives.super_count` in step.
- Seed 42 (25 Nov → 31 Mar): 1 calf (Kapila), 952 milkings, 89 health + 23 breeding events, 23 honey harvests (~50 kg in the coffee flow), 2 colonies lost and 3 boxes re-stocked.
- Tests share one coffwe_test run via `tests/conftest.py`. 142 tests pass (history → state, Wood peak, milking rules, breeding rules, calving records, dry-off, conception per service, vaccination ages, checkups, long-run mastitis rate, apiary invariants, Postgres write).
- **Open issue for Phase 3/4:** `hive_overview` uses `CURRENT_DATE` (real clock) but Postgres now holds simulated events through Mar 2027, so durations for future-dated rows come out negative. Needs a decision on the twin's notion of "now" (sim clock vs wall clock).

**M6 — pests & disease + IPM: done (2026-11-25)**
- `src/coffwe/sim/pests.py`: **berry borer** per (block, variety) — infestation-pressure index (bored share = 1 − e^−P), one generation per 311 degree-days >14.9 °C, breeding only in host berries (≥120-day berries, ripe/over-ripe, fallen-berry reservoir that carries it through the dry season), losses to picking, heavy rain, starvation, trapping, Beauveria; weekly Poisson **pheromone trap counts** (flight peaks after harvest). **Leaf rust** — infection from temperature-weighted leaf-wet hours (M2 hourly), temperature-dependent latent period, sporulation, leaf fall and regrowth, Bordeaux protection washed off by rain; Robusta ~resistant.
- Coupled to coffee: bored berries lose 35% of their weight before picking; rust defoliation reduces berry fill this year and next year's bud set (1 Dec carry-over).
- `management.ipm`: monthly lures for 140 traps; Saturday scouting of 100 berries/leaves per block (sampling noise); Beauveria at ≥5% sampled bored (≥21 days apart); Bordeaux only above a rust threshold + 14-day infection-risk index (≥30 days apart); never on a wet day; gleaning once a block's harvest is over; planned jobs buy stock ahead.
- `run --no-ipm` = counterfactual estate (no traps, sprays or gleaning), saved as a separate `-noipm` run. Seed 42: borer loss 0.8 t (IPM) vs 5.6 t (none); unmanaged infestation 25–36% by Jan–Mar vs ≤5% managed; Arabica rust peaks in Oct at 29% (IPM) vs 37% (none).
- Fixed a latent truth-store bug: reads lost same-day row order (unstable sort), which made the inventory ledger look negative.
- 157 tests pass (rust/borer laws, physical bounds via Hypothesis, Bordeaux/Beauveria/gleaning effects, trap response, IPM rules and inventory, managed vs unmanaged estate).

**M7 — machines, organic loop, engine-wide validation: done (2026-11-25). Phase 2 complete.**
- New table `asset_events` (migration `3f01a1982438`): the maintenance log — failure / repair / maintenance with wear since last service. Both `coffwe_dev` and `coffwe_test` migrated.
- `src/coffwe/sim/machines.py`: every asset wears in its own unit (h, cycles, km, days); failures from a conditional Weibull (wear-out, k > 1), calibrated so each machine's yearly use gives a realistic breakdown chance (e.g. pulper ~once a season); repair times and spares (pulper screen, drip emitters); pre-season service on 15 Oct; rural power cuts run the generator. **Breakdowns have consequences**: no pulper → washed cherry waits; no polyhouse film/curtain → rain stops drying; failed pump/valve → missed irrigation; no pickup → dispatch waits.
- `src/coffwe/sim/organics.py`: dung (5% bodyweight/day) → biogas slurry (fertigates B6/B7) + vermicompost pits with coffee pulp → vermicompost 60 days later, spread on each block once its harvest is over; weekly cattle/chicken feed; petrol for weeding (Dec–Jan) and shade lopping (Feb–Mar); diesel for the generator.
- **Weather now depends only on (seed, calendar day)**: generated in calendar-year chunks with state carried across New Year. Previously the run length changed every day's weather (found when extending the run) — a twin must never rewrite past weather.
- Fixed: "harvest over" ignored the *next* season's young berries (so 2027 gleaning/feeding never happened); ledger stock now sums exactly what's recorded (rounding drift).
- Default run is now 1 Jan 2026 → 30 Apr 2027 (485 days, ~2.5 s) to include post-harvest work.
- `uv run python -m coffwe.sim report` → `docs/phase2-report.md` (weather, water balance, crop, harvest, livestock, pests with/without IPM, breakdowns, inventory flows).
- 195 tests pass, incl. engine-wide laws across 3 weather years (water, cherry and stock conservation; batch life-cycle order; failure→repair pairing; seasonal calendars; determinism), a KS test that simulated lifetimes are Weibull, and the Postgres write of the maintenance log.
- Lesson: a few test bounds had been tuned to one seed's weather year; the new weather exposed it, and the multi-seed engine tests now guard against that.

**Phase 3 — live feed: in progress.** Plan: `docs/plan-phase-3.md` (decisions: one sim clock with speed control as the estate's "now"; replay Parquet truth behind a `TruthSource` interface, live simulator in Phase 8; GCP Pub/Sub bridge last, quota-guarded).

**Environment change (2026-11-25):** Postgres moved **17 → 18** because the Homebrew TimescaleDB build (`timescale/tap/timescaledb` 2.32.1, formula trusted individually) requires 18. `postgresql@18` runs on port 5432 with `shared_preload_libraries = 'timescaledb'` (original conf saved as `postgresql.conf.before-timescaledb`); `postgresql@17` is stopped and unlinked but still installed as a fallback. Both databases were recreated and rebuilt from the repo (migrations + seed + `sim run --db`) with identical results. Mosquitto 2.1.4 installed (not yet configured/running).

**Phase 3 M1 — sim clock + virtual sensors: done (2026-11-25)**
- New ground truth in the simulator: `sim/hydrology.py` (quick-flow + baseflow linear reservoirs → Stream 1/2 flow; check-dam reservoir water balance with irrigation withdrawals, seepage, spill and recorded **shortfall** when irrigation outruns storage) and `sim/wildlife.py` (nocturnal background passes + seasonal elephant visits along the corridor). Datasets `water_hourly`, `wildlife_hourly`, `elephant_visits`.
- `src/coffwe/feed/`: `clock.py` (SimClock with speed/pause, ManualClock), `truth.py` (`TruthSource` + `ParquetTruthSource`: every one of the 65 sensors at 15-min reporting — interpolated state variables, amounts split to preserve totals), `devices.py` (per-sensor bias/gain, bounded drift, noise, resolution, stuck/spike faults, tipping-bucket rain gauge with clogging, rain detector false alarms/misses, motion misses/false triggers; per-station solar battery with brownouts and a Gilbert–Elliott radio link with store-and-forward late bursts, losses and duplicates), `schema.py` (Pydantic wire format + topic scheme), `observed.py` (writes `observed_messages` + `observed_labels` next to the truth).
- Seed 42: 3.03M readings in ~22 s; 98.6% on time, 1.3% late (bursts up to ~12 h), 0.08% lost; ~6,300 labelled faults. No brownouts in this monsoon (batteries sag to 3.74 V in July) — tests force one with a dull spell.
- Design note for Phase 8: devices compute the observed stream offline per sensor (vectorized); live mode will need an incremental version behind the same interfaces.
- 216 tests pass.

## Not done yet — the exact next steps

**Phase 3 M2 — Mosquitto + device publishers: done (2026-11-25)**
- `infra/mosquitto/acl` (committed): least-privilege roles — `devices` publish readings/status and read the clock, `ingest` read-only, `admin` runs the clock. `feed/broker.py`: `broker setup` writes random passwords into `.env` and config/password file into `data/mosquitto/` (localhost only, no anonymous); `broker start` runs Mosquitto in the foreground.
- `feed/publisher.py`: one MQTT client per station (own client id, retained "online", **last-will "offline"**), four device-group processes (weather, field, process+water, corridor) replaying `observed_messages` paced by the clock; brownouts → offline/online status; catch-up when behind.
- `feed/runner.py`: the orchestrator owns the clock — retained `coffwe/v1/clock` (sim time + wall anchor, so every process computes the same "now"), live `ClockCommand`s on `coffwe/v1/clock/set`, **ready barrier** (clock starts paused until all groups are loaded and connected — without it, startup at 3600× was hours of backlog).
- CLI: `python -m coffwe.feed broker setup|start`, `observe`, `run --speed --start --hours`, `clock --speed|--pause|--resume`.
- Measured: 6 sim-hours at 3600× → 1,566/1,566 readings delivered, 0 late; 2 sim-days at 86,400× → 12,543/12,543 delivered but the field group (≈3k msg/s per process) falls behind — complete but late above ~40,000×.
- Fixed a latent bug: `TruthStore.write` into an existing dataset *appended* files (running `feed observe` twice would have doubled the feed); writes now replace.
- 226 tests pass (incl. ACL, delivery completeness, last-will on a crashed station, live speed change, brownout status) — each test module runs its own throwaway broker on a free port.

## Not done yet — the exact next steps

**Phase 3 M3 — TimescaleDB + ingestion: done (2026-11-26)**
- Migration `62824d1d8ecd`: `CREATE EXTENSION timescaledb`; `sensor_readings` **hypertable** (7-day chunks, PK `(sensor_id, measured_at)` so ingestion is idempotent, `quality` ok/out_of_range, `late`, `received_at`, `seq`, `battery_v`; no Timescale default index so `alembic check` stays clean); compression settings (segment by sensor); **continuous aggregates** `sensor_readings_hourly` / `_daily` in real-time mode (quality='ok' only), created in an `autocommit_block()` because they can't run inside Alembic's transaction; `station_status_events`, `ingest_rejects` (dead-letter), `sensor_stations.last_seen_at`. Round-trips cleanly.
- `feed/ingest.py` (`python -m coffwe.feed ingest`): aiomqtt + async psycopg; **persistent MQTT session** (broker queues messages while ingestion is down); Pydantic validation, unknown/malformed → `ingest_rejects`; out-of-range flagged not dropped; duplicates absorbed by the PK; batched `INSERT … SELECT FROM unnest(…) ON CONFLICT DO NOTHING`; station status events + `last_seen_at`; sequence-gap counting; rollups refreshed as the *sim* clock crosses midnight (Timescale policies run on the wall clock, which our sim-time data ignores).
- **Wire format gained `sent_at`** (gateway transmit time): lateness is judged from it. Using ingestion's own sim-clock receive time had made pipeline jitter look like field delay (0.25 real s at 7200× = 30 sim min → 36 "late" vs 6 real).
- Seed now refreshes the rollups after TRUNCATE (aggregates keep materialized buckets otherwise).
- Measured: 7 sim-days at 43,200× → 43,613/43,613 unique readings stored, 163 duplicates absorbed; ingestion keeps up (the field publisher is the bottleneck at that speed).
- 238 tests pass (incl. exactly-once storage, late flags vs answer key, rollup = raw average, replay idempotence, fault flagging + dead letters, persistent session across an ingestion outage).

## Not done yet — the exact next steps

**Phase 3 M4 — the twin's "now" + end-to-end validation: done (2026-11-26)**
- Migration `b65f77288bd4`: `estate_clock` (single row, `CHECK id = 1`) + SQL functions **`estate_now()`** (same anchor/speed formula as the MQTT processes; falls back to wall time with no row) and **`estate_today()`** (IST date). Ingestion mirrors every MQTT clock message into it; `seed` sets it to 25 Nov 2026 (paused); `sim run --db` to the run's end (paused).
- **`hive_overview` is now an "as-of" view** on `estate_today()`: the database holds simulated events *later* than "now" (the simulator writes a whole season, the feed replays it), so the view counts only colonies, queens and harvests that have happened by then. Negative ages fixed; this is the pattern every Phase 4 twin view needs.
- `python -m coffwe.feed validate` (self-contained: throwaway broker, fresh passwords, empties only the time-series tables) → `docs/phase3-report.md`: funnel scheduled → measured → transmitted → stored, network delay, observed-vs-truth error per sensor type, fault detectability by simple rules, rollups vs truth.
- **Full-season result (25 Nov → 30 Apr, 982k messages at 40,000×, ~6 min): zero pipeline loss** — all 978,969 radio-delivered readings stored; 3,059 duplicates absorbed; late flags match the answer key exactly; only 44 of 161 spikes (and none of the stuck values, false triggers, misses) are caught by the range rule → Phase 6 anomaly detection.
- Found and fixed three ways the pipeline was losing ~2,500 readings at full speed: (1) the orchestrator stopped groups at `until` while they still had a backlog; (2) publishers could disconnect with QoS-1 messages in flight; (3) **Mosquitto's default `max_queued_messages` of 1,000 silently dropped messages** for a briefly slow subscriber — now 500,000 (and `max_inflight_messages 200`). The report also stopped hard-coding "lost nothing": it's computed, and broker drop warnings are counted. Field publishers split into two processes (`field_a`, `field_b`).
- 250 tests pass (incl. estate_now running/paused/fallback, as-of hive views on three days, nothing lost when the clock outruns the publishers, end-to-end validation on the test DB).

## Not done yet — the exact next steps

**Phase 3 M5 — GCP Pub/Sub bridge: done (2026-11-27). Phase 3 complete.**
- **Cloud resources** in `coffwe-estate-dt` (created with your approval; all free tier):
  - APIs enabled: `pubsub`, `iam`, `iamcredentials`.
  - Topic `coffwe-sensor-readings`; pull subscription `coffwe-twin-pull` (1-day retention, 60 s ack deadline, expires after 31 idle days).
  - Service account `coffwe-bridge@coffwe-estate-dt.iam.gserviceaccount.com` with **only** `roles/pubsub.publisher` **on that topic**, no user-managed keys; your account has `roles/iam.serviceAccountTokenCreator` on it (impersonation). Verified it *cannot* read the subscription.
  - Your Application Default Credentials: `~/.config/gcloud/application_default_credentials.json` (outside the repo).
  - To remove everything: `gcloud pubsub subscriptions delete coffwe-twin-pull`, `gcloud pubsub topics delete coffwe-sensor-readings`, `gcloud iam service-accounts delete coffwe-bridge@coffwe-estate-dt.iam.gserviceaccount.com` (all with `--project coffwe-estate-dt`).
- `feed/bridge.py` (`python -m coffwe.feed bridge [--dry-run]`, `bridge-check`): read-only MQTT client with a persistent session → **envelopes** of up to 200 readings/status as gzip JSON lines (Pub/Sub bills each request ≥ 1 KB — batching is >50× cheaper) → Pub/Sub as the impersonated service account. **Quota guard**: persistent monthly ledger `data/bridge/budget.json` of estimated billed bytes (publish + delivery, each ≥ 1 KB), cap **5 GiB/month** (`BRIDGE_MONTHLY_BYTES`); envelopes that would cross it are held back and counted — local MQTT/TimescaleDB keep everything.
- Live check: 6 sim-hours → 1,620 items in 10 envelopes → Pub/Sub → pulled back: **1,566/1,566 readings + 54 status**, ~41 KiB of budget.
- `new_client(..., clean_session=)` now a proper parameter (persistent sessions for ingestion and the bridge).
- 257 tests pass (envelope round trip and compression, billing floor, batching cost, ledger persistence and monthly reset, hold-back at the cap, forwarding through a real broker into an in-memory sink).

## Not done yet — the exact next steps

**Phase 4 — the living estate and its digital twin: in progress.** Plan: `docs/plan-phase-4.md` (revised 2026-12-01 after you reviewed the first, satellite-map version and asked for a virtual 3D estate, entity-level tracking, a hierarchical navigator, and a simulation that lives continuously under your control).

**Phase 4 M1 — the virtual estate world: built 2026-12-01 (all blocks + detailed models), not yet committed**
- `twin/world.py`: organic block outlines (one smooth domain warp bends every shared edge identically, then widths are corrected until every block is back at its true acreage — 70.0 ac, no overlaps); estate boundary hugging the blocks; streams, reservoir; terrain from the blocks' own elevation ranges (ridge south ~1,300 m, entrance north ~1,200 m) with hillocks and Stream 2's valley. Every building stands on a **level terrace** cut into the slope (footprint + 6 m margin + 8 m apron, smoothstep blend back into the hillside; neighbouring terraces meet in a step), so the ground never cuts through a wall.
- `twin/placement.py`: every entity placed deterministically — **all ten blocks** (44,950 plants; the first pass was the B3/B5/B10 pilot with 11,710: coffee in contour rows, Arabica on the higher side, areca rows or border, shade trees, every pepper vine on a named support; tags match the database exactly), 10 core buildings, 41 machines/valves, 12 cattle (calves by their mothers), the poultry flock, 24 hives on the ridge fence, 18 sensor stations, 60 workers (pickers in the blocks in season). Machines stand under the open processing shed, on the drying yard, or on the apron in front of their building; the solar array on the store roof.
- Migration `8bd3239b440f`: `world_entities` (key, kind, area, navigator group, x/y/z, attrs). `python -m coffwe.twin build-world` fills it.
- API: `/api/world` (land + terrain grid with land classes), `/api/entities`, `/api/entity/{key}` (place + estate record + live picture), `/api/area/{code}`; the old satellite `/api/geometry` is gone. App files served `no-cache`.
- Web app (Three.js 0.160, no build step): 3D terrain, broadleaf forest around the estate; `static/models.js` builds low-poly models from simple shapes merged into one geometry each (coffee bushes with cherries, areca palms with fronds and nut bunches, pepper vines, five shade-tree forms, humped Malnad Gidda cattle and calves, hens, workers by role with pickers' baskets, Newton hives, sensor stations with a health light, every machine by type — pickup, power tiller + trailer, pulper, tanks, washing channel, huller, drying beds, polyhouse, biogas, vermicompost pits, genset, rooftop solar, pump, valves, tools, lab benches — and each building in its own style); tens of thousands of plants via instancing; `/api/*` gzip-compressed; orbit/zoom down to a single bush; click to select; **left navigator** estate → area → category → row/species → entity with attributes inline (no right-hand panel); search; a Trees toggle; ground coloured by block or live soil moisture / leaf wetness / air temperature; station health colours. `?nolive&select=<key>` for screenshots.
- 272 tests pass.

M1 committed and pushed as `cab9339`.

**Phase 4 M2 — entity-level state and health: built 2026-12-01, not yet committed**
- Your choices: show **both** the simulator's truth and what the estate actually knows (scouting), switchable; the calibrated **block model stays the authority** and plants share out its totals.
- `sim/plants.py` (`PlantLayer`): all 44,950 plants as numpy arrays. Traits (vigour, age -> yield factor). Daily, per block x variety: when the block's rust / bored-berry share rises, the increase is shared among plants by exposure (sparse distance kernel over infected neighbours: rust ~2.5 m, borer ~4 m, plus background) x susceptibility x room left; when it falls, all scale down (hot spots persist). Cherries = the block's crop shared by yield factor x leaf health. Plants **add up exactly** to the block (rust means, kg of cherry). Mortality (background, defoliation, severe water stress, age), deaths before the day's sharing; replanting of gaps in the monsoon window (15 Jun–31 Jul). Pepper **quick wilt** (soil-borne, waterlogged monsoon soil, spreads vine to vine, mostly fatal); areca **koleroga** fruit rot; storm-felled shade trees. Status: healthy / young / water stress / rust / severe rust / borer / quick wilt / fruit rot / dead.
- **Scouting** (the estate's knowledge): field workers scout 2 rows per block weekly (Mondays), grade rust 0–3 with human errors (light rust missed 35%, off by one 15%, 2% false alarms), count bored berries in 30 on every 5th bush; 5% of pepper/areca checked; pickers report dead bushes once.
- `sim/entities.py`: daily status + health for each cow (milking / dry / ill / under treatment), hive (strong / fair / weak / low stores / empty), machine (Weibull reliability from wear; 0 when broken) and **worker** (at work / day off / sick / on leave; activity and location — picking in a block from the harvest book, scouting, field work, or at their workplace).
- Fixed on the way: the soil model reports FAO-56 Ks (1 = no stress); first wiring read it upside down.
- Migration `9e99e95304af`: `plant_state` (weekly, hypertable, ~1M rows from the records start), `plant_events`, `plant_observations`, `entity_state` (daily, hypertable); COPY-loaded by `sim run --db`. The twin rebuilds `world_entities` on start if a re-seed emptied it.
- Twin: `twin/health.py` + `/api/health?view=truth|known` (as of the estate's today), entity health/history/scouting records in `/api/entity/{key}`, plant status counts per block in `/api/area/{code}`.
- Web app: **Show: Natural / Health · truth / Health · known** — plants coloured by status (trees lowered automatically), unknown plants grey in the known view; status lights over animals, hives, machines, people; workers move to each day's work (or are absent); status dots in the navigator; health panel with a history sparkline, scouting records and life events; truth-vs-known status bars per block.
- Seed 42 season: rust rises through the monsoon to ~14k bushes in Sept–Oct, borer patches at harvest, ~7% of pepper vines lost to quick wilt, ~0.7%/yr coffee mortality. The dry season shows most coffee water-stressed: that's the soil model's Ks (< 0.35 across unirrigated blocks Feb–Apr) — worth revisiting with irrigation policies in M3.
- Dev DB clock set to **15 Dec 2026** (mid-harvest) for viewing: `uv run python data/scratch/set_clock.py 2026-12-15T10:00` (scratch helper).
- 281 tests pass.

M2 committed and pushed as `3431b12`.

**Phase 4 M3 — the living estate + your controls: in progress (not yet committed)**
M3 is split: M3a steppable estate + live service · M3b live sensors · M3c controls (Nature + Manage panels) · M3d weather you can see · M3e the working estate (agents, trackers).

*M3a — done.*
- `sim/estate.py` — `Estate`: the whole simulation one **hour** at a time (`step_hour`, `step_day`, `step_until(t)`, `now`); day-start decisions at hour 0, the daily models after hour 23; `WeatherFeed` generates weather a calendar year at a time (identical to batch). Workers' days and the daily entity status are now produced inside the day step; water (`WaterModel`) and wildlife (`WildlifeModel`) step hourly inside the estate. `engine.run` = step every hour + write — **byte-for-byte the same outputs** (regression fingerprints in `tests/golden/`, `python -m coffwe.sim fingerprint [--write]`; re-recorded once, on purpose, when wildlife/water became stepping models: wildlife draws in a different order, water differs by float rounding ≤0.05 m³).
- Found and fixed two determinism bugs from M1/M2: plant placement seeded with Python's per-process `hash()` (the simulator and twin could lay out blocks differently!) → crc32; pickers' reports iterated a `set` → sorted. Test: placement identical across processes with different PYTHONHASHSEED.
- `Estate.trim(before)` forgets output logs already in Postgres (only logs no model reads back).
- `sim/db.py` — `LiveWriter.write_day`: one finished day into Postgres (new rows + updates for batches that moved on, ended colonies, replaced queens, machine status), sharing COPY helpers with the bulk writer.
- `live/` — `LiveClock` (anchor: estate time S at wall time W, speed, running; mirrored into `estate_clock` and the retained MQTT clock), `LiveEstate` (bootstrap: simulate 1 Jan 2026 → today ~20 s, write history in bulk, continue in real time; tick: simulate the hours the clock passed + 2 h lookahead, write finished days, trim, **checkpoint** = pickled estate, atomic). Restart resumes where it stopped (`--catch-up` jumps to the real date).
- `python -m coffwe.live run [--speed N] [--fresh] [--catch-up] [--no-sensors]` runs the estate **and** the twin web app (one process); `GET /api/estate`, `POST /api/estate/clock {speed|running}`; header controls ⏸ / speed 1×…86,400×.

*M3b — done.*
- `feed/live_devices.py` — the Phase 3 devices made stateful (same constants): drift, noise, spikes, stuck episodes, clogged gauge + tipping-bucket remainder, detector/motion errors; station battery + brown-out, Gilbert–Elliott radio, store-and-forward buffer with late bursts, duplicates, seq.
- `live/feed.py` — each simulated hour → true value of all 65 sensors → 15-min readings (states interpolated to the next hour = why the estate runs 2 h ahead; amounts split) → queue by delivery time → published from **per-station MQTT clients** (last-will offline) when the clock reaches them; ingestion stores them as before. Fresh starts backfill the sensors' last 3 days. Fault labels → `data/live/labels/<day>.parquet` (Phase 6).
- `coffwe.live` starts Mosquitto + ingestion itself if needed (own process groups, pid file, leftovers cleaned on next start) and stops them on exit.
- Live check: 20k readings MQTT → TimescaleDB, late bursts and out-of-range spikes flagged as in Phase 3; twin header shows live weather again.
- 294 tests pass (incl. checkpoint/resume exactness, live days = straight simulation, live devices behaviour, feed interpolation, clean throwaway DB `coffwe_live_test`).

**How to run now:** `uv run python -m coffwe.live run` (resumes; first time bootstraps) → http://127.0.0.1:8000. Don't also run `feed run` / `twin serve` — this replaces them.

*M3c — done (your controls).* Every control is a dated record in the estate's **control book** (`sim/controls.py`), consulted where it acts; audit trail in `control_log`; all no-ops by default (fingerprints prove it).
- **Nature panel** (simulator side): weather sliders (temp, rain, cloud, wind, humidity), scenarios (drought, failed/heavy monsoon, cloudburst, heat wave, storm, harvest rain), climate shift, weather calendar; **introduced outbreaks** at a spot or random bush — rust and berry borer (block model raised by exactly what the plants got), **white stem borer** (new: tunnels Arabica stems, kills in ~8 months, spreads to sunny neighbours in Apr–May/Oct–Dec flights; twice-yearly tracing + uprooting policy), pepper quick wilt, areca koleroga, mould on the drying yard (outturn loss).
- **Manage panel** (twin side): 34 **policies** (`sim/policy.py`; defaults = the old constants) — harvest & workers, water (incl. new dry-season irrigation limited by the reservoir), pests & disease, hives & cattle (incl. sugar feeding), soil tests, machine service; **orders** — irrigate, spray, fertilize, picking crews, hive work, service/repair, replant, soil test; **fertilizer calendar** + **soil fertility** (`sim/nutrients.py`: N/P/K/pH per block, mineralisation, uptake, leaching, acidification, slow release; shortfalls cost fruit set, vigour and rust resistance; the default organic-leaning calendar keeps every block sufficient, so the baseline crop is unchanged); `soil_tests` table (lab error).
- **Advisor** (`twin/advisor.py` + knowledge base `twin/knowledge.py`): rules over what the estate *knows* (scouting, soil-moisture sensors, soil tests, maintenance log, beekeeper's records) → recommendations with evidence, severity and one-click orders. Seed of Phase 5.
- Fixes on the way: hive "low stores" threshold (an M2 edit had silently missed — now below 0.6 kg); new inventory items MOP and NEEM-CAKE.
- Migrations `8e37db4bc022` (control_log), `b18fcdb01efc` (soil_tests).

*M3d — done (weather you can see).* Sun position from the estate clock (real solar geometry for 13.4°N), dawn/dusk/night sky, cloudiness from the solar sensor, drifting clouds, rain streaks from the rain gauge, trees and palms swaying with the measured wind (vertex shader). All from the twin's *observed* weather.

*M3e — done (the working estate).* In the live estate (only: batch runs and golden fingerprints are untouched), everyone and everything moves minute by minute (`sim/agents.py`, `sim/paths.py`):
- **Paths**: the 5 m terrain grid as a walkable graph (roads 1.0, inside blocks 1.8, buildings 4.0, water/outside impassable, a gate lane); shortest routes from ~30 hubs precomputed with Dijkstra.
- **Agents decide picking**: the manager sends crews at dawn (`plan_picking`); pickers walk to their block, pick bush by bush (nearest ripe bush not yet claimed), carry 14 kg baskets to the collection point to be weighed, take breaks and lunch. Their weighed baskets *are* the harvest book; a picked bush regrows ripe cherry over ~12 days (`picked_on`). Field gangs spray/weed/fertilize/scout, supervisors, the lab, workshop, milkers, the beekeeper, the night watchman; cows graze the paddock and go to the shed; hens; tiller, pickup and the collection lorry drive.
- **Elephants**: the corridor model's visits become herds browsing along the outside of the fence at night.
- **Workers' live data** in the navigator (new PEOPLE branch): what they're doing now, started/finished, worked, breaks, picked so far (weighed), in the basket now, walked today, live coordinates — read from the track *as of the estate clock*.
- **Trackers** (the "known" view): worker Bluetooth badges heard by zone gateways (every 5 min, ~10% missed — zone only), GPS on the tiller and pickup (1/min, ±4 m), cow GPS collars (every 15 min, ±8 m) → MQTT `…/track` → ingestion → `tracker_pings` hypertable (migration `2fb2d11a8158`) → `/api/agents?view=known`. The twin's **Movement** switch: *truth* (simulator) vs *tracked* (zone rings with people spread inside, GPS points).
- **Sensors live** in each station's panel: every reading as it arrives, changed values flash.
- **Weather extras** from what sensors report: wet ground and puddles (build with reported rain, dry over hours), dawn mist (RH ≥ 95% and a low sun), lightning in storms, sprinklers over blocks being irrigated.
- On the day the estate switches from batch to agents, the dawn manager may find nothing worth a round (the batch picked at dusk), so a fresh live estate attaches its agents from *yesterday*: that gap lands in history, not today.
- 321 tests pass (`tests/test_agents.py` new).

M3 committed and pushed 2026-12-03 (`9359709`).

**Phase 4 M4 — the twin on the live estate: in progress (started 2026-12-03).** Decided: the twin is its own service reading only Postgres; Kalman estimates of soil water, ripe crop, and animals & hives; reconciliation = infer interventions from the data, then check against orders and records; in the app a twin view with ±, truth-vs-twin scoring, and a reconciliation log. Steps M4a–M4e in docs/plan-phase-4.md. **M4 built (2026-12-04), not yet committed.**

- *M4a soil water* (`twin/soilwater.py`): ensemble Kalman filter (50 members) around the simulator's own bucket model, driven by the *measured* mast weather; state per block = (soil water, probe bias). Lessons: covariance inflation blew up the weakly-observable bias (removed); additive process noise biases a nonlinear bucket (kept small); sustained innovations = water nobody told the twin about -> an inferred **water gain** event. Offline 2026 (seed 42): error 0.0032 m3/m3 vs 0.027 raw probe and 0.006 physics alone; truth inside +-2 sd 94%; all 10 irrigations detected, 1 false alarm.
- *The twin as its own service* (`twin/runner.py`, `python -m coffwe.twin run`, started by `coffwe.live run` as a child process): reads only Postgres, processes each estate hour with whatever has arrived by then, writes `twin_state` (value, sd, 'estimated') and `twin_events` (migration `2719bde607e1`); checkpoint + fingerprint (sim physics + estimator code); waits for a fresh estate's sensor backfill, replays the books (crop season, last 3 weeks of herd/hives) on a fresh start.
- *M4b crop* — new estate records (simulator, own random streams; golden only gained the new datasets): blossom diary, October crop count, weekly ripeness scouting, picking register, daily weather register (migrations `08f7a4caa7bd`, `0b9d3fb92a29`). Twin (`twin/crop.py`): EnKF per block x variety over (crop factor, ripening timing, ripe pool by age) on the simulator's ripening physics; block temperatures from field stations, else the register's mast reading moved to the block (lapse + shade cooling), else normals (normals ran ~1 degC warm and ripened the crop weeks early -- the reason for the register). Hanging cherry error: physics only 364 kg -> + count 179 -> + ripeness 76 -> + register 56 kg (truth mean 124), 92% inside +-2 sd.
- *M4c cows and hives* (`twin/livestock.py`): milk per cow = textbook scalar Kalman filter on her level vs the breed's Wood curve (linear in log litres); weight = scalar KF between monthly weigh-ins; hives = EnKF on the bee physics with a new weekly **hive inspection** record (migration `697e8f2fddfe`). Hive stores 0.24 kg vs 0.61 for 'last inspection'; milk forecast at the noise floor (0.66 vs 0.68 L); **all 3 mastitis cases detected as one milk-drop episode each, no false alarms** (a 2-days-running rule caught the gradual one).
- *M4d reconciliation* (`twin/reconcile.py`): water gains -> your order / dry-season policy / reservoir fell (unrecorded) / unexplained (clogged gauge?); milk drops -> recorded illness or 'check her'; every order checked against the data (irrigate -> probes, spray/fertilize -> stores used on that block, pick -> register, soil test -> lab, service -> maintenance log). The twin reads what you asked for, never the simulator's report of doing it.
- *M4e in the app*: 🧠 Twin drawer (Score: error and honest-coverage per category, graded live by the simulator's truth; Reconciliation log, filter to mismatches); twin estimate +-2 sd beside the truth in block, cow, hive and probe panels; ground 'Soil water · twin estimate'. API `/api/twin`, `/api/twin/events`, `/api/twin/score`. The observed-twin service now only clears its own rows.
- 335 tests pass (new: test_twin_soilwater, test_twin_crop, test_twin_livestock, test_twin_reconcile).

**M4 fixes (2026-12-07), found by explaining the block panel on the live estate:**
- *Soil water missing from the twin:* `twin_state`'s key lacked `source`, so the observed twin's hourly row and the estimator's row for the same block/hour collided and one was silently dropped. Key now (time, entity, attribute, source) -- migration `741d2138e35e`, which empties the table first because TimescaleDB keeps the old key on existing chunks (the first attempt was an empty migration: always check the schema after migrating).
- *The twin's hours were 30 min off:* hours were floored in the database's timezone (+08:00 here) instead of IST.
- *Crop 2-9x too high live:* the picking register's kg per bush measured pickers' **rotation** (a bush picked every ~12 days holds all that ripened since), not the crop hanging; offline tests used strip-picking and missed it. The register is now used only for the kg removed. Agent-picked season: 106 kg error (was 1,007), 98% inside +-2 sd.
- *The live estate stopped writing its books on 30 Jan:* a requeen order stored the queen's origin as "purchased" (not allowed by the schema) and the new reign didn't close the open one; the error was swallowed. Fixed both, and a failed write now shows in the log, in /api/estate and as a red warning in the header. The twin's daily estimators wait for each day's books (the weather-register row) instead of running on an unwritten day.
- 337 tests pass.

**Phase 4 M5 — diagnosis: in progress (started 2026-12-07).** Decided: four diagnosis methods (model residuals, cross-sensor, per-sensor statistics, station-health causes); flag + quarantine + suggested fix; fault injection from Nature; alerts for blocks, cows, hives, machines and **inventory** (low stock + next requirement, produce stores with stages) -- which adds the **pepper and areca harvests** to the simulator. Steps M5a-M5d in docs/plan-phase-4.md. **M5 built (2026-12-08), not yet committed.**

- *Fault injection* (`feed/live_devices.py`): Nature control `sensor_fault` -- stuck, drift (per day), clogged gauge, failing battery (drains ~a third a day, voltage sags, then brownout), broken radio (buffers until fixed) -- labelled in the answer key. Manage order `sensor_service` (clean / recalibrate / replace / battery / radio) -> the **sensor maintenance log** (`sensor_service_log`, migration `51969b1a5ce9`) -> the feed repairs the device and ends the fault control.
- *Diagnosis* (`twin/diagnosis.py`, run hourly by the twin on everything that **arrived**): stuck (identical runs, length from each sensor's noise vs resolution; not at a physical limit), spikes (held one reading: back to the old level = spike, agrees = a real level change), soil-probe drift (the filter's learned bias moving beyond its own +-, after a 7-day warm-up), temperature/humidity drift vs the mast moved to the block, clogged gauge (the drying-yard detector says rain, the gauge doesn't), failing battery (falling daily voltage, brownout forecast), browned out (offline and silent), radio fault (silent 12 h+ while online), and **network outage** (most stations silent at once = the shared link, one alert, not eighteen). Alerts in `twin_alerts` (migration `68d1eaec6638`) with evidence and a suggested order; open sensor faults are **quarantined** (kept out of the estimators); a recalibrated probe's learned bias is reset.
- *Fault trial* (`evaluate.diagnosis_trial`): six weeks of April-May truth through the live devices, six faults injected and repaired six days later -> **6/6 caught, 6/6 cleared after repair, 0 false alarms** (stuck 1 h, battery 24 h before brownout, radio 12 h, drifts ~2.5-3 days, clogged gauge at the first real rain). Replay of 66 days of live readings: stuck 1/1, **spikes 63/63, no false spikes**. Live score (Twin -> Score): every labelled fault caught, 0 alerts without a fault.
- Lessons: a spike test against a lagging median flags real dusk humidity ramps; deciding a spike before the next reading flags the first step of a real level change; readings at physical limits legitimately repeat; a last-will "offline" after a service restart isn't a brownout (readings prove life); learning a probe's calibration isn't drift; a quarantined probe's frozen bias can't show recovery; most stations silent at once is the network, not the radios.
- *Entity alerts* (`twin/alerts.py`, daily): blocks (drying toward the wilting point with days left, rust weather, cherry going over-ripe), cows (milk drop, weight loss, overdue vaccinations/pregnancy checks), hives (expected stores below 0.3 kg within a week, weak colony), machines (broken down -- urgent when it blocks the season's work -- wear, service overdue); each with an order where one fits.
- *Pepper, areca and the stores* (`sim/produce.py`, own random stream; golden only gained `produce_lots`): pepper ~0.6 kg dry a vine (two rounds Dec-Mar, threshed, 5 good drying days), areca ~3 kg dry a palm (three rounds Nov-Feb, 45 drying days), honey lots from every hive harvest; stages harvested -> drying -> stored -> dispatched (migration `7799a14e3b41`). Twin (`twin/inventory.py`): stock, days of cover, low stock, runs out, **the next requirement** (fertilizer calendar x hectares vs stock, with a buy-by date), bags for the rest of the harvest from the crop estimate, produce stuck in a stage.
- *App*: Twin drawer -> **Alerts** (by category, severity, evidence, quarantine tag, "Do it" for suggested orders), **Stores** (produce by stage, inputs with cover and next need), Score -> **diagnosis vs the answer key**; Nature -> **Break a sensor**; Manage -> Orders -> **Sensor service**; station panels show the twin's diagnosis. API `/api/twin/alerts`, `/api/stores`, `/api/twin/diagnosis`.
- 358 tests pass (new: test_sensor_faults, test_twin_diagnosis, test_twin_alerts, test_produce_and_stores).
- *Alerts you've acted on* (2026-12-08, your request): "Do it" now sends the order **and** marks the alert actioned in one step (`POST /api/twin/alerts/{id}/action`, refused if already actioned). The Alerts tab lists **Needs attention**, **Actioned** (the order and its status: pending / done / cancelled) and, on request, **Recently resolved**. An actioned alert whose order is done but whose problem the twin still sees **2 days later** returns to Needs attention ("Do it again", with the earlier order noted). Orders sent from an alert before this change are linked by their note. The twin now *merges* its updates into an alert's details so the actioned mark survives.
- *Hive feedings count* (2026-12-08, your request): every feeding of sugar syrup -- from a "feed hive" order or the sugar-feeding policy -- goes into the beekeeper's **feeding log** (`hive_feedings`, migration `c932033a7dfc`); the twin adds it to that colony's stores the day it happens (from the record, not from the order), and reconciliation checks each feed order against the log (matched / not done). Golden unchanged (the policy is off by default). 362 tests pass.

**Phase 4 M6 — classical ML: in progress (started 2026-12-09).** Decided: models learn from what the estate knows, predict the truth, tested on unseen seeds; a baseline-to-boosting ladder per task; ~30 varied seasons; M6a = data factory + yield, rust & borer risk, soil-moisture forecast, learned fault detector, and weather (an IMD-like regional forecast feed corrected locally, MOS) + report; M6b = picking load, machine failure risk, drying/milk/honey, the twin's Forecasts tab and a scoreboard. Steps in docs/plan-phase-4.md.

**M6a — done (2026-12-09), awaiting your review before M6b.**
- *Regional forecast feed* (`sim/forecast.py`, dataset `regional_forecast`): an IMD-like district forecast issued each evening for 1-7 days -- ~2 degC warm and ~25% short of the hill's rain, errors growing with lead, a chance of rain fading to climatology; humidity and temperatures are wrong *consistently with* its rain call (an earlier version leaked the true rain through them).
- *Data factory* (`ml/factory.py`, `ml/datasets.py`): 30 seeds x Jan 2026-May 2029 (two full seasons of records each), variants standard / no-ipm / no-irrigation / lean / rich fertilizer; features from what the estate knows (device model readings, the twin's soil filter replayed, records, the forecast), targets from the truth; 24 train / 6 test seeds; datasets under data/ml (gitignored).
- *Ladders* (`ml/models.py`): baselines -> ridge/logistic -> random forest -> gradient boosting. On the unseen seeds: weather MOS tmax 1.12 degC (+22% over climatology; the raw forecast is worse than climatology), wet-day Brier +33% over the forecast as issued; soil water 1-7 d +43% over persistence of the twin's estimate; rust risk AUC 0.98 (+66% Brier), borer AUC ~0.92 (+35%); yield estate total within ~4% in October (crop count ~16%), ~5% in June; fault detector = M5 on spikes, faster on stuck but ~10x the false alarms -- M5's rules stay.
- *Report*: docs/phase4-m6a-report.md (`python -m coffwe.ml report`).
- *Simulator fixes found by long runs*: seasonal pickers were hired for the first season only (80% of later crops fell) -> the picking season recurs (`in_picking_season`); calf names ran out in year 3. Golden run unchanged by both.
- 371 tests.

## Open decisions already made (don't re-ask)

- Beginner coder, intense pace, wants full/detailed learning — explain the *why*, not just the *what*.
- GCP always-free tier only, no spending, ever.
- Python end-to-end.
- Docker deferred to Phase 9 (containerize once there's something real to containerize).
- Postgres does triple duty: relational now → TimescaleDB (Phase 3) → pgvector (Phase 7), same engine throughout.
- Classical ML before deep learning (Phase 6), so it's possible to tell whether DL actually helped.
- Prompt for input liberally — the user explicitly asked to be consulted on real decisions and small distractions, not just big ones.
- Phase 4 (2026-12-01): virtual 3D estate, no real maps; block physics + individual plants; pilot = B3, B5, B10 + core with machines, livestock, hives, workers; controls = policies + direct orders; live clock = real time from today, speed adjustable, checkpointed.
