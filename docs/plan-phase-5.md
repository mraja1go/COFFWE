# Phase 5 — AI brains v1 (rule-based)

*Planned 2026-12-19.* The roadmap: "first agents as explicit rule engines + orchestrator
skeleton + human-notification inbox". The estate is run today by the simulator's baseline
manager, which partly peeks at the truth (it sends pickers by the *true* ripe cherry and forces
blossom irrigation from the *true* blossom state). Phase 5 hands those decisions to brains
that know only what a real estate could know.

## Decisions (made 2026-12-19)

- **Four brains:** Water, Harvest, Pest, and Herd, hives & machines.
- **Authority per brain:** off / advise (proposals go to an Inbox: you approve, edit or reject)
  / act within limits (routine, bounded actions go ahead and are logged; anything outside the
  limits still comes to you).
- **Handover:** when a brain is on, the baseline manager stops doing that area's job, so
  nothing is done twice; off again, the baseline resumes.
- **Evaluation, both ways:** paired full-pipeline runs (M9's harness, same seed: brains vs the
  baseline) for the verdict, and the brains on the live estate to use day to day.

## Principles

- **Knowledge only.** Brains run in their own process and read only the database: the twin's
  estimates and forecasts, alerts, the estate's records, the policies and orders. Never the
  simulator. They act the way a manager does: through orders, by the front door (the live
  estate's API and its checks).
- **Explicit rules.** Each rule is a readable row: when (a condition on what's known), what
  (an order), why (the evidence, with numbers and dates), how urgent, and its limit. No
  learning yet (Phase 6), no language model yet (Phase 7).
- **Every decision explained and logged:** proposed, approved or rejected (by whom), sent,
  carried out, and whether the twin saw it work.
- **A person decides what matters.** "Act" covers only bounded, routine work; the limits are
  yours to set.

## Milestones

**M1 — The framework.**
- `coffwe.brains`: a process of its own, started with the live estate like the twin.
- *The situation:* one snapshot of what the estate knows, as of the estate clock (soil water
  and its forecast, the ripe crop and picking load, scouting and pest risk, hives, herd,
  machines, stores, workers, reservoir, weather forecast, open alerts and orders).
- *Brains and rules:* a brain is a set of rules plus its limits; a rule proposes order drafts
  with evidence and urgency.
- *The orchestrator:* runs the brains on a schedule (a nightly plan for tomorrow, after the
  day's books, and an hourly look for anything urgent); gathers proposals; resolves conflicts
  over shared things (reservoir water, pickers and field gangs, stock) and clashes (no
  Bordeaux before forecast rain or on a block being irrigated); drops what is already
  ordered; routes each to act or to the Inbox.
- *The Inbox:* a table of proposals and decisions, an API, and a 📥 Inbox drawer in the app
  (approve, edit, reject, with each proposal's brain, rule and evidence; a count in the
  header).
- *Authority and handover:* per-brain policies (off / advise / act) and limits; the simulator's
  baseline skips an area whose brain is acting.
- *Follow-up:* every order a brain sent is checked against the data (the twin's
  reconciliation): carried out? did it help?

**M2 — Water and Harvest brains.**
- *Water:* blossom and backing irrigation from the blossom diary and the twin's soil water;
  dry-season irrigation from available water and its 7-day forecast; within the reservoir's
  water and reserve. Limits: mm per block per day, reservoir reserve.
- *Harvest:* each day's picking crews from the twin's ripe and over-ripe cherry per block and
  the picking-load forecast; rain cutoff; rotation; pickers available. Limits: pickers on
  hand.

**M3 — Pest, and Herd, hives & machines brains.**
- *Pest:* Bordeaux and Beauveria from scouting (people and machines), the per-bush twin and
  the pest-risk forecasts; spray gaps, stock and forecast rain; gleaning after harvest.
- *Herd, hives & machines:* hive feeding and harvests from the twin's stores estimates and
  forecast; cow care from the vet book and the twin's milk alerts; machine service from the
  breakdown-risk forecast and the maintenance log.

**M4 — Evaluation and the live estate.**
- Paired full runs, same seed and weather: brains acting vs the baseline, 90+ days; harvest,
  losses, water, sprays, labour, stress, money; a report and a chart page.
- The brains on the live estate (your authority settings); the guides.

**(M1-M4 done 2026-12-20: the brains match the truth-peeking manager on the harvest, beat it on water, trail it on the berry borer; see docs/phase5-findings.md.)**

## Done when

The four brains run on the live estate under your authority settings, every decision is in
the Inbox or the log with its evidence, and a paired run says, with numbers, where the brains
beat the baseline manager and where they don't.
