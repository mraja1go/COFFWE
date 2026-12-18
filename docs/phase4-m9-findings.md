# Phase 4 M9 — what the validation found

The scorecard is `docs/phase4-m9-validation.md` (generated; rerun with
`uv run python -m coffwe.validate run` then `report`). This page is the story behind it:
what broke, what was fixed, and what is left to decide.

## How it was run

- **A fresh estate, end to end, apart from the live one:** its own database
  (`coffwe_validate`), MQTT broker (port 1884), web app (port 8100) and folder
  (`data/validate/run/`); seed 4242; 90 estate days, 16 Dec 2026 to 16 Mar 2027, at 1,800×
  (74 minutes). Machine scouting was on ("both"). Snapshots of every score every 10 days; a
  copy of the estate and twin at day 30 for the what-if hindsight check.
- **The live estate:** the same twin, diagnosis, scouting and forecast scores.
- **Realism:** the simulator against 10 years of reanalysis weather and published ranges for
  Karnataka plantations.
- **Rules set before the final results were seen:** coverage pooled over all snapshots, the
  per-bush twin pooled weighted by sick bushes, delays in wall seconds, and every forecast
  compared with its own test score *for the same calendar months*. Two targets were corrected
  after the first results: rain against hill-estate gauges (Phase 2 had made rain gauge-like
  on purpose; the new check had ignored that), and honey over the season the hives are
  actually simulated. Both are stated in the scorecard.

**Result: 61 of 76 checks pass.** Every failure below was checked and is real.

## Bugs found and fixed (6)

1. **Every sensor reading lost on a new database.** Ingestion read its list of sensors once,
   at start-up, before a fresh estate had registered them: 46,146 readings rejected as
   "unknown sensor". The live estate never showed it because its sensors were registered
   long ago. *Fix:* unknown messages wait for a catalog reload (at most every 10 s) and are
   rejected only if still unknown. Test added.
2. **Twin → Score graded nothing since M6b.** A second `SCORED` constant (the forecast models)
   in `twin/views.py` silently replaced the first (the estimates). *Fix:* renamed
   `FORECAST_SCORED`; the assistant and the report read the right key. Test added.
3. **The estate's status call crashed once a day.** Between a day's last hour and its close,
   `hour` is 24; reading the time then raised an error. At 1,800× it hit within 60 estate
   days and stopped the run. *Fix:* hour 24 is 00:00 tomorrow; the harness retries a failed
   poll. Test added.
4. **The validation's twin wrote over the live twin's checkpoint.** The twin's checkpoint was
   the only absolute path in the code. *Fix:* relative to the working folder, like every
   other state file; and the twin now saves on SIGTERM (before, a stop lost up to a day).
   The live checkpoint was restored from the live twin itself; it resumed with its history
   intact (run 31, 319,431 estimates, 1,357 alerts).
5. **Rust risk scored worse than a coin toss (Brier 0.30).** The scoreboard graded blocks
   *already* above the threshold, where the model (trained only on blocks still below) says
   ~1% and the truth is "yes". On the question it was trained for, its Brier was 0.000.
   *Fix:* the scoreboard grades rust and borer only where the block was below the threshold
   on the day the forecast was made.
6. **Misleading comparisons in the report itself**, caught before publishing: estate-minute
   delays at 1,800× (now wall seconds), whole-year test scores for a December–March run (now
   same months), a zero-width what-if range failing on rounding, and the live scoreboard taken
   from a service running older code (now recomputed from the database).

## Real weaknesses (not fixed: your decisions)

| Finding | Evidence | Likely cause | Fix, and its cost |
|---|---|---|---|
| **Soil water overconfident after a cold start in the dry season** — *fixed 18 Dec, see below* | fresh run: inside ±2σ only 35% (10% by day 60); bias grows +0.007 → +0.021 while ±σ shrinks 0.016 → 0.006. Live estate: 90%, error 0.005 | the twin learns each probe's bias after heavy rain; started in December it can't, and the ensemble's spread collapses with no rain to stir it | variance inflation for the probe biases (and a floor on spread) in `twin/soilwater.py`. *Changes the twin's fingerprint: the live twin rebuilds from scratch on its next restart* |
| **Soil-water forecast 4–6× its test error**, fresh *and* live — *its cause fixed 18 Dec* | 0.017 / 0.013 against 0.003 / 0.004 on test, same months | the model predicts the *change* from the twin's soil estimate, so it inherits that estimate's error. Live, over 90 days, it beat "no change" by 26% (0.0124 against 0.0168), but the twin's estimate was itself off by 0.012 at forecast time (0.016–0.018 too wet in Oct–Nov; good again by January, when M9 looked) | fix the twin's soil filter (above). *Not* a retrain: see the note below |
| **Cherry ripening forecast 2.5× its test error** on the fresh run (passes live) | 87.5 kg against 35.5 | built on the twin's crop estimate, which a cold-started twin gets wrong | warm the twin before trusting it |
| **Machine breakdown forecast 1.8–2.2× its test Brier** | 0.045 / 0.041 against 0.024 / 0.019 | rare events: even on its test seasons it barely beats the base rate (Brier skill −0.4%); it was chosen for ranking (AUC), not for its chances | judge it by ranking; a better model needs better inputs, not a retrain |
| **Hive stores forecast 5× on the live estate** (passes on the fresh run) | 0.193 against 0.038 | the live estate's hives are in a long dearth, beyond what the training seasons saw | more varied training seasons (a longer dearth); not a retrain on the same seasons |
| **Cow weight overconfident** — *fixed 18 Dec, see below* | inside ±2σ 71% fresh, 45% live | the weight filter's process noise is too small between monthly weigh-ins | larger process noise in `twin/livestock.py` (*fingerprint: live twin rebuilds*) |
| **Per-bush twin finds 59% of rust-sick bushes** (target 80%) | people alone 7%; false alarms 5.5% | the drone sees little under 85–100% shade (it caught 29%); the rover reached ~12,000 of 30,000 bushes in these weeks | more rover time, or the drone's flags trusted more; the live estate (months of looks) found 99% at its peak |
| **Rain: the live twin no worse than the district forecast?** No: worse (1.25 against 0.94) | fresh run: twin 0.37 against district 0.50 | the live estate's weather has been changed by your Nature controls; drift | retrain; check Nature controls in that window |
| **Picking is too slow in the simulator** | 18.6 kg Arabica, 33.7 kg Robusta per picker-day; published 30–80 | the pick-rate model | recalibrate `sim/harvest.py` (changes the golden fingerprint) |
| **What-if from the truth expected 4.6% more cherry than was picked** (belief range covered it) | 43,231 against 44,621–45,509 | what-if copies run without the people-level agents (20× faster); the agents pick a little less | calibrate the fast picking to the agents' rate |
| **Memory 1.9 GB** against the free e2-micro VM's 1 GB | peak over the run | simulator (45,000 plants) + twin ensembles + sensors in one machine | split the simulator from the twin for the cloud, or a different free shape (Phase 9 work) |
| **Lag spikes at 1,800×** (worst 9.7 estate hours, median 0) | 15% of samples over 4 h, all through the run | a day's closing work and the nightly forecasts take up to ~20 wall seconds | none needed at 1×; run validations at 900× |

**Note, 18 December: the models were retrained, and nothing changed.** M9 first blamed
several forecast misses on drift since training ("the simulator changed after M6"). Rebuilding
all 30 training seasons on today's simulator gave datasets byte-for-byte identical to the old
ones for soil water, picking, hives, machines and yield (M8's machines are off in the
simulator's default mode, which the data factory runs); only the pest dataset's three scouting
columns differed. Every retrained model scored the same on its test seasons, to four decimal
places (rust −1%, borer +1%). So the drift explanation was wrong: the misses come from the
twin's own estimates (soil water, the crop after a cold start) and from conditions the training
seasons didn't cover. The retrained models replaced the old ones (the old copies were deleted).

**Fixed, 18 December: soil water and cow weights.** Neither problem was in the twin's filters.
- *Soil water:* the twin decided an hour was ready by the clock (20 minutes after it ended),
  before most of its readings had arrived: 59% came later at 1,800×, and on the live estate
  whole stretches did after the computer slept and the clock raced ahead. Replaying the same
  filter on this run's stored data: with only the readings the twin had, error 0.024, bias
  +0.019, 42% inside ±2σ (this run measured 0.021 and 35%); with every reading, 0.004, +0.001,
  93%. *Fix* (`twin/runner.py`): a data watermark, so an hour waits until the newest delivered
  mast reading is 20 minutes past it (or the mast has been silent for 6 hours): 0.006 and 89% in
  the replay. The live twin was rebuilt with it (its old history is backed up in
  `data/backups/twin-2026-12-18/`): July 2027–January 2028, error 0.0116 → 0.0014, inside ±2σ
  75% → 100% (35% → 100% in November).
- *Cow weights:* the simulator put on a growing animal's whole month of weight in one jump at
  the monthly weigh-in, so its true weight sat flat while the twin, assuming daily growth, ran
  ahead: on the live estate all 11 growing animals were 6–11 kg high, all 9 adults within
  0.7 kg. *Fix* (`sim/livestock.py`): young stock grow daily; the weigh-in adds only the month's
  random deviation (the same random draw, so nothing else moved; the golden fingerprint changed
  only for weights and what follows from them: dung, compost, fertilizer, soil nutrients). On
  the same seed: growing animals' error 6.5 → 0.2 kg, inside ±2σ 27% → 100%.

## What passed

- **The pipeline:** 99.93% of scheduled readings delivered, every delivered reading stored,
  0 rejects, median delay 5.5 wall seconds; all 456,800 scouting detections ingested and
  99.2% processed.
- **Weather forecasts:** the twin beats the district forecast on rain, maximum and minimum
  temperature and the chance of rain on the fresh run.
- **Rust, borer and milk forecasts** within their test scores; **hive stores** on the fresh
  run.
- **Estimates:** milk, ripe cherry hanging, hive stores and hive strength honest (≥ 86% inside
  ±2σ; milk and hive stores so wide they could be tighter).
- **Diagnosis on the live estate:** 40 of 40 sensor faults caught, 4 alerts with no fault.
- **Realism:** temperature, humidity, rain (as designed), clean coffee per hectare (613 kg),
  pepper (0.61 kg a vine), areca (3.0 kg a palm), milk (6.1 L a cow a day), honey (5.5 kg a
  hive in the main flow).
- **Cost:** 2.5 GB of database a year at 1× and 0.02 GiB a month of cloud messages, far
  inside the free tier.

## Lessons

- **Run it fresh.** Three of the six bugs (empty catalog, the twin's checkpoint path, hour
  24) could never appear on the long-running live estate. A new database, a second estate
  and high speed each exposed something.
- **Validate the validator.** Half the first failures were the report's own unfairness
  (units, seasons, rounding, stale code). A check that hasn't been tested is a guess.
- **Grade the question the model was asked.** Rust's coin-toss score was the grading, not
  the model.
- **Two names, one meaning, no warning:** Python keeps the last definition silently. A test
  of the behaviour (does Score grade anything?) is what catches it.
