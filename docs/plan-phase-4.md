# Phase 4 — The living estate and its digital twin (plan, revised)

_Agreed 2026-11-27; **revised 2026-12-01** after your review of the first map. The satellite map is dropped. The estate becomes a **virtual 3D world** where every plant, tree, animal, building, machine and person has a place and a state; the simulator becomes a **live service** that runs continuously like a real estate, under your control; and the twin tracks it entity by entity before the analytics layer is built on top._

## Decisions

| Decision | Choice |
|---|---|
| World | **Virtual 3D**, no real maps or imagery. Irregular, natural estate and block boundaries (each block still at its true acreage); procedural hilly terrain from the estate's own elevations (1,200–1,300 m); streams, reservoir, roads, forest buffer |
| Entities | Every entity placed and tracked: coffee bushes in contour rows, shade trees, pepper vines on their support trees, areca palms, buildings and facilities, machines, cattle, hives, sensor stations, and **people** working in the fields |
| Rendering | **Three.js** in the browser (instanced meshes handle tens of thousands of plants), fly/zoom from the estate to a single bush |
| Navigation | No right-hand details panel. A **hierarchical navigator**: estate → block / core → row or area → entity, as drop-downs showing each entity's attributes and health. Picking one flies the camera to it |
| Plant detail | **Block physics + individual plants**: soil, weather and microclimate per block (shared); per plant its own traits (vigour, age, yield potential), health, rust on its leaves, borers in its berries, ripeness, death and replanting. Rust and borers spread to neighbouring plants |
| Pilot | **B3, B5, B10 and the central core**, with machines, livestock, hives, sensor stations and workers. ~11,700 individually tracked plants. The other seven blocks keep their block-level simulation and are drawn simplified until we expand |
| Live estate | The simulator becomes a **service**: it continues from the recorded history into **today, at 1× real time**, speed adjustable (60×, 3600×…), with **checkpoints** so a restart resumes where it stopped. The batch engine stays (same models) for generating many seasons of ML training data |
| Your control | **Policies** (standing rules: picking days and crews, block priorities, hive harvest interval and minimum stores, irrigation, spray thresholds, feeding, maintenance) **and direct orders** (one-off commands: send a crew to B3 tomorrow, harvest hive HV-07 now, irrigate B5, service the pulper). Every change is logged, takes effect in the live estate, and the twin picks it up from the data |
| Sensors | The Phase 3 virtual devices go **incremental** (live), feeding MQTT → ingestion → TimescaleDB exactly as before |
| Analytics | Unchanged in intent (physics-informed estimation, drift/fault diagnosis, classical ML, what-if) — now running on the live estate, after the world and the live service exist |

## Milestones

**M1 — The virtual estate world (pilot).** Organic geometry for the whole estate (true block areas); terrain; placement of every pilot entity with stable IDs and positions stored in Postgres; a 3D web app with the hierarchical navigator and fly-to. Non-pilot blocks drawn as simplified patches.

**M2 — Entity-level state and health.** Per-plant individual traits and health; plant-to-plant spread of rust and borers; mortality and replanting; per-cow, per-hive, per-machine and per-worker status (workers move between sites with their tasks). An entity state history (hypertable) so any entity's health can be followed over time, and shown in the navigator and the 3D view.

**M3 — The live estate service + your controls.** (expanded 2026-12-02)
- *M3a* steppable `Estate` (hour by hour), checkpoint/resume, live service on the estate clock writing each day to Postgres. **Done.**
- *M3b* live sensors: stateful devices -> MQTT -> ingestion, 2 h lookahead. **Done.**
- *M3c Nature panel (simulator side) — done:* live weather sliders (temperature, rain, cloud/sunshine, wind, humidity), scenario presets (drought, failed monsoon, heavy monsoon/cloudburst, heat wave, storm, unseasonal harvest rain), climate shift, weather calendar; **introduce pests and diseases** (leaf rust, berry borer, white stem borer, pepper quick wilt, areca koleroga, mould on the drying yard) at a block or a spot.
- *M3c Manage panel (twin side):* standing **policies** — harvest & workers, water (incl. dry-season irrigation limited by the reservoir), pests & disease, hives & cattle, and a **fertilizer calendar** (with a soil-nutrient model and soil tests); one-off **orders** — irrigate/spray a block, picking crews, hive actions, service/repair machines, replant gaps.
- *M3c Advisor:* an agronomy & fertilizer **knowledge base** and rules that turn what the estate knows (scouting, sensors, soil tests, records) into recommended actions you can accept as orders — the seed of Phase 5's rule-based brains.
- Every control is logged (audit trail) and is a no-op by default (the regression fingerprints prove the baseline is unchanged).
- *M3d* weather you can see: sun and day/night on the estate clock, clouds, rain, wind in the trees. **Done.**
- *M3e* the working estate (live only): full agent simulation — workers walking a path network and doing their jobs (pickers decide the harvest basket by basket), cattle, hens, vehicles, elephants at the fence; workers' live day in the navigator; trackers (badges + gateways, vehicle GPS, cow collars → MQTT → `tracker_pings`) as the twin's *known* positions, switchable with truth; live sensor readings per station; wet ground, mist, lightning, sprinklers. **Done.**

**M4 — The twin on the live estate.** Reconciliation of interventions (it notices irrigation, sprays, harvests, breakdowns, your orders) and physics-informed estimation (Kalman filters around the simulator's own models), entity by entity where observed. (decided 2026-12-03)
- The twin is **its own service** (`python -m coffwe.twin run`): it reads only Postgres (and what ingestion stored from MQTT), never the simulator, and writes its beliefs to `twin_state` (value ± sd, source).
- *M4a* the twin service + **soil water per block**: the simulator's bucket model predicts from the *measured* weather; the field stations' soil-moisture sensors correct it (Kalman filter); blocks without a sensor are estimated with a wider ±.
- *M4b* **ripe crop per block**: the coffee model's ripening predicts; harvest weighings (and scouting) correct.
- *M4c* **animals and hives**: cow weight and milk yield from the milking records; hive stores and strength from the beekeeper's inspections.
- *M4d* **reconciliation — infer, then check**: detect interventions from the data (moisture jumps without rain → irrigation; stock movements → spray/fertilizer; weighings → harvest; sensor gaps and maintenance records → breakdowns), match them with your orders and the records, flag "ordered but not done" and "done but not recorded".
- *M4e* in the app: a **twin view** (estimates with ± in each panel), **truth vs twin scoring** (error, and how often the truth falls inside the ±), and the **reconciliation log**.
- Added on the way: new estate records the twin needed (your choice: blossom diary, crop count, picking register, ripeness scouting; plus hive inspections and a daily weather register), each with human error and its own random stream. **M4a–M4e built 2026-12-04.**

**M5 — Diagnosis.** Sensor drift and faults, station health, entity health alerts; scored against the fault labels. (decided 2026-12-07)
- *M5a* **sensor diagnosis** (twin side), four methods together: model-based residuals (each reading vs what the twin's physics expected), cross-sensor consistency (rain gauge vs soil probes and the drying-yard rain detector; neighbouring stations' air temperature and humidity; leaf wetness), per-sensor statistical checks (flatline, spike, rate of change, CUSUM drift) and **station health causes** (radio outage with a late burst coming, flat battery after dull days, offline). Response: **flag, quarantine** (the estimators stop trusting the sensor until it recovers) **and suggest a fix** (clean the gauge, recalibrate or replace the probe, change the battery) as an order you approve; the estate carries the job out and the twin checks the sensor is healthy again.
- **Fault injection** in the Nature panel: stick a probe, make it drift, clog the rain gauge, drain a station's battery, cut its radio. Every fault (natural or injected) is labelled, so diagnosis is scored: precision, recall and detection delay per fault type.
- *M5b* **entity alerts** from the M4 estimates and the records: blocks (days to wilting point, rust weather, borer risk), cows (milk drops, weight loss, overdue vaccinations or pregnancy checks), hives (stores heading below the danger line), machines (wear in the failure zone, service overdue, breakdowns that block work).
- *M5c* **inventory**: the simulator gains the **pepper harvest** (Dec–Mar: spikes picked, threshed, sun-dried) and the **areca harvest** (Oct–Feb: bunches cut, nuts dried), and **produce stores** for coffee, honey, pepper and areca with their stages and storage; the twin raises low-stock alerts and forecasts the next requirement and when (fertilizer calendar, spray thresholds, feed, fuel, packaging).
- *M5d* in the app: an Alerts view, station health with its cause, quarantined sensors marked, the stores (inputs and produce), the diagnosis score; the new Nature fault controls and Manage sensor-service orders.
- Added on the way: a **network outage** alert (most stations silent at once is the shared link, not each radio). **M5a-M5d built 2026-12-08.**

**M6 — Classical ML.** Yield, rust and borer risk, soil-moisture forecasts, a learned sensor-fault detector — trained on many simulated seasons, evaluated on held-out seeds. (decided 2026-12-09)
- Every model learns only from what the estate **knows** (sensors, records, the twin's estimates) to predict the **truth**; trained on ~24 seasons, tested on ~6 seeds it has never seen.
- A **ladder** per task: a baseline (persistence / climatology / the M5 rule / the raw forecast), then linear or logistic regression, then a random forest and gradient boosting -- so it's clear what each step buys.
- *M6a* the **data factory** (~30 seasons, several years per seed, with policy variety: no pest management, no irrigation, leaner fertilizer) + the core models: **yield** per block, **rust & borer risk** (threshold crossings 2-4 weeks ahead), **soil-moisture forecast** (1-7 days), a **learned fault detector** head to head with M5's rules -- and **weather**: the simulator publishes an IMD-like **regional forecast** (1-7 days, errors growing with lead time, a hillside bias) and a local model corrects it with the estate's own mast (**Model Output Statistics**). A written **model report**. You review after M6a. **(M6a done 2026-12-09.)**
- *M6b* the additional forecasts -- **picking load** (ripe cherry per block, weeks ahead), **machine failure risk** (next month), **drying time, herd milk and hive readiness** -- the live twin running the models daily (a **Forecasts** tab, block panels, risk-driven alerts), and a **scoreboard** grading past forecasts against what happened on your estate. **(M6b done 2026-12-09: docs/phase4-m6-report.md.)**

**M7 — What-if.** Fork the twin's current state and try alternatives (your proposed policy change vs the current one) across plausible weather, before applying it to the live estate. (decided 2026-12-09)
- Start from **both**: the twin's belief (the live estate copied, then what the twin estimates -- soil water, crop, hive stores -- overwritten with draws from its estimates) and the truth (an exact copy); the gap shows what the twin's uncertainty costs.
- Try: **standing rules, the fertilizer plan, one-off orders, nature scenarios** (late/weak monsoon, dry spell, outbreaks).
- Compare: **harvest & losses, costs & resources, risks, money** (an editable price list -> profit per plan).
- Horizon chosen per run (30 / 90 days / season's end); ~20 plausible weathers (the first week from the corrected forecast, then other years' weather for the same dates). **(M7 done 2026-12-09: Manage -> What-if.)**

**M8 — Machine scouting.** (decided 2026-12-09; all ten blocks have run at plant level since M1, so M8 became this.) Weekly scouting of every plant by machines, switchable against the human scouts:
- *M8a, the fleet (simulator):* a **drone** (RGB + multispectral) surveys every plant weekly from above -- canopy rust, leaf loss, water stress, dead or missing bushes, cherry colour -- but is blind under heavy shade and to borer inside berries, and doesn't fly in rain or strong wind; a **ground rover** follows up on the bushes the drone flags and works the gentle blocks -- leaf undersides, borer holes, ripeness counts -- slowly, with a battery, not on steep wet slopes. Both are machines that wear and break down. A per-plant **detection model**: misses, false alarms and confidence by disease stage, shade, slope and camera. A standing rule **scouting mode**: people / machines / both.
- *M8b, IoT and processing:* the devices run their detector **on board** and send per-plant **detections** (tag, position, rust, borer, leaf loss, ripeness, confidence) over MQTT, store-and-forward when out of range, into a raw table; a **processing stage** matches detections to plants by position, de-duplicates, applies confidence thresholds and **calibrates against the human scouts** where both saw the same bush, before anything reaches the twin -- observations tagged with who saw them and how sure.
- *M8c, the per-plant twin and the app:* with full coverage, the twin estimates **every bush's** rust and borer from its detections and its neighbours', graded against each plant's truth; pest-risk models retrained with machine-scouting inputs; the what-if compares the scouting modes (labour vs machine costs, how fast outbreaks are caught); the 3D app shows drones and rovers on their routes, a scouting-coverage map, a Nature control to break a camera, and a detection-quality score.

**(M8 done 2026-12-10; pest models not retrained on machine inputs -- see PROGRESS.)**

**M9 — Validate and close.** (decided 2026-12-09) An end-to-end validation, both on a **fresh full-pipeline run** (new seed, separate database, simulator -> sensors and scouting machines -> MQTT -> database -> twin -> forecasts -> what-if, at high speed over months, checkpointed; one command reruns it) and on the **live estate's** history. Covers simulator realism, the pipeline and the twin, forecasts and what-if hindsight (does what happened fall inside the what-if's range, from a checkpoint months back?), and cost and performance against the GCP free tier. A committed report plus a chart web page, with a pass/fail per check. Phase 4 complete.

**(M9 done 2026-12-17: 61 of 76 checks pass; six bugs fixed; see docs/phase4-m9-findings.md.)**

## Done when

- The estate lives continuously; you can watch it in 3D down to a single plant, change how it's run, and see the consequences — and the twin follows.
- Twin estimates, diagnoses and models are each measured against the truth and reported.
- Tests pass; `PROGRESS.md` updated; committed and pushed.
