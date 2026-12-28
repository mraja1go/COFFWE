# Phase 6 — AI brains v2 (machine learning and optimisation)

*Planned and approved 2026-12-23.* The roadmap: "forecasting, anomaly detection,
optimisation models trained on simulator history". Phase 4 (M6) already forecasts nightly with
classical models, and Phase 5's rule brains act on those forecasts. Phase 6 puts learning into
the **decisions** themselves, tunes the rules by simulation, rebuilds the weak forecasts, and
tries machine learning on sensor faults. Classical ML only (no deep learning yet), so we can
tell later whether deep learning helps.

## Where we start

- **Phase 5's rule brains** match the truth-peeking baseline manager within about 1% on three
  seeds (harvest, water, borer, bees, machines, money). Their remaining weakness is **sensing**:
  in a thinly scouted block, the true borer can sit above both scouting's and the traps' action
  levels for weeks.
- **The M6 forecasts** are good for weather, rust, borer risk, picking load and milk, and weak
  for **machine breakdown** (2.5x the base rate at best, too weak to act on), **hive stores in a
  long dearth**, and the **pest models**, which were never trained on machine scouting.
- **The twin's sensor diagnosis** is rule-based (stuck, spike, drift, clogged, battery, radio)
  and caught 40 of 40 faults on the live estate; an ML "second opinion" runs hourly, notes only.
- **The training factory** runs 30 seasons fast (seeds 1000–1029, the last 6 held out), but on
  the baseline manager, with no brains and no machine scouting.

## Decisions (made 2026-12-23)

- **Scope, all four:** learned decisions; policies tuned by simulation; sensor anomaly
  detection; better weak forecasts.
- **Training data:** new training seeds, kept strictly apart from the test seeds.
- **Judging:** three-way paired runs on the test seeds -- baseline manager, Phase 5 rule brains,
  Phase 6 learned brains. A learned brain replaces a rule brain only where it is better.

## Also decided (approved 2026-12-23)

1. **Seed sets.** *Training:* 2000–2029 (30 seasons). *Validation* (for choosing between
   models and settings): 2030–2034. *Test* (never looked at until the verdict): 4242, 5151,
   6262, plus three new ones, 7373, 8484, 9595, so rare events (breakdowns, colonies) get six
   years instead of three.
2. **A fast harness for training and tuning.** A full run with the twin takes about 75 minutes,
   too slow for hundreds of seasons. The fast harness runs the batch simulator with the brains
   reading a **records-only situation**: the same scouting samples, trap counts, blossom diary,
   machine log and sensor readings the estate writes, with the simulator's own measurement
   noise, but no twin (a simple stand-in fills the twin's estimates from the records). About a
   minute a season. It's checked against full runs first: if the two disagree about what the
   brains would do, the fast harness isn't used for that decision. The verdict always uses the
   full system on the stepped clock.
3. **Optimisation tool:** **Optuna** (open-source, free, a new dependency) for the threshold
   search -- it tries settings, learns which regions do well, and stops early on bad ones. The
   alternative is a plain grid search with no new library, slower and coarser.
4. **Prefect stays deferred** to Phase 10 (retraining pipelines). Phase 6 retrains by command,
   as M6 does.

## Principles

- **Learn from what the estate knows, grade against the truth.** A model's inputs are only what
  a real estate could know; the simulator's answer key supplies the labels (what really
  happened) for training and grading. A model that uses the truth as an input is a bug.
- **Never test on what you trained on.** Training, validation and test seeds stay apart; every
  number in a verdict comes from test seeds.
- **A model must beat the simple thing.** Each learned model is compared with its rule or
  baseline (as M6 compared each forecast with "no change" and the base rate). If it doesn't win,
  it isn't used.
- **Explained decisions, as in Phase 5.** A learned brain's proposal carries its evidence: the
  prediction, its uncertainty and the inputs that drove it ("predicted borer 6.1% (4.3–7.9%) in
  B10: traps 32 a trap, last scouted 9 days ago, two dry weeks").
- **The same authority and limits.** Learned brains use the same off / advise / act levels,
  limits, Inbox and readiness check. Learning changes how a brain decides, not who decides.

## Milestones

**M1 — Training data and the fast harness.**
- Factory v2: the 30 training and 5 validation seasons, with machine scouting on, run under the
  baseline *and* under the rule brains, and the new datasets each decision needs (below).
- The fast harness: brains on a records-only situation in the batch simulator.
- Its check: on validation seeds, fast-harness decisions against full-run decisions (the same
  sprays, crews and irrigation on the same days?). Where they disagree, the reason is written
  down.

*(M1 done 2026-12-26: the harness runs the twin's real daily estimators (your choice), a year in ~13 min, and agrees with full runs on two seeds; 70 factory seasons, all clean.)*

**M2 — Better weak forecasts.**
- **A borer nowcast** per block: today's *true* borer level estimated from scouting (however
  thin), traps, weather and the last spray -- with an uncertainty. This is the sensing gap,
  attacked directly, and it feeds M3's Pest brain.
- **Machine breakdown:** features from the wear physics (usage since service against each
  machine type's typical life), more seasons, and a survival-style model; graded on whether a
  service would actually pay.
- **Hive stores** through a long dearth; **pest risk** with machine-scouting summaries.
- Each against its M6 model on validation seeds; promoted only if better.

*(M2 done 2026-12-27: all four forecasts beat what they'd replace -- borer nowcast 98.6% vs 78% of bad weeks caught at 1% vs 13.6% false alarms; machine breakdown a modest win, its ceiling set by chance; hive stores 25-45% more accurate; pest risk AUC 0.94 vs 0.87, rust 79% vs 5% caught at 50%.)*

**M3 — Learned decisions.**
- **Pest:** spray from the nowcast (predicted borer against your threshold, with its
  uncertainty) instead of thresholds on raw scouting and traps.
- **Harvest:** crews from predicted ripe cherry for tomorrow (not today's estimate), weighing
  over-ripe losses against picker-days.
- **Water:** irrigation from predicted stress days and the forecast rain, weighing pump hours
  against stress.
- Each as a learned variant of its Phase 5 brain (same orders, limits, evidence and Inbox), so
  the rule version stays available.

*(M3 done 2026-12-28: an engine switch per brain; four learned brains; on the validation seeds the learned Pest brain cuts rust and borer on every seed for ~Rs 35,000 a year more copper; learned Harvest +2.8% picker-days; margin -1.9% overall -- see docs/phase6-m3-validation.md.)*

**M4 — Policies tuned by simulation.**
- Each brain's settings (spray action level, trap level, gap days, crew sizing, blossom and
  backing timing, service risk) searched on the training seeds with the fast harness:
  maximise the rough margin, with limits on borer peaks, water stress and stores.
- Checked on validation seeds; the tuned settings become the rule brains' new defaults only if
  they win there. Your standing rules (thresholds you set) stay yours: tuning proposes, you
  accept.

**M5 — Sensor anomaly detection.**
- An ML detector trained on the feed's fault labels (stuck, drift, clogged, battery, radio,
  spikes), compared with the twin's rules on test seeds: faults caught, false alarms, and hours
  to detection.
- Used as the twin's diagnosis only where it beats the rules (or combined: rules for the clear
  cases, ML for the subtle ones).

**M6 — Evaluation and the live estate.**
- Three-way paired runs on the six test seeds on the stepped clock: baseline, rule brains,
  learned brains. A report, findings and a chart page.
- On the live estate: each learned brain available beside its rule version, under your
  authority settings.

## Compute and cost

- Factory v2: about 35 seasons × 2 managers in the batch simulator, a few hours on the Mac.
- Tuning: a few hundred fast-harness seasons per brain, an evening each.
- Verdict: six test seeds × three arms on the stepped clock, about 4–5 hours side by side.
- All local. Nothing touches the cloud; no spending.

## Done when

Each learned model has been compared with the simple thing it replaces; the learned and tuned
brains have been judged against the Phase 5 rule brains and the baseline on six untouched test
seeds; and every brain on the live estate -- rule or learned -- runs under your authority
settings with its evidence in the Inbox.
