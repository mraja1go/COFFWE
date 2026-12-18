# Phase 4 M9 — end-to-end validation

*Generated 2026-12-17T19:31:07 by `uv run python -m coffwe.validate report` (data: `data/validate/results.json`).*

**The fresh run:** seed 4242, from 2026-12-15T20:49 to 2027-03-16T08:24 (estate time) at 1800×, 74 minutes of wall time; bootstrap 23.2 s; what-if snapshot at 2027-01-14T22:42. Findings and fixes: `docs/phase4-m9-findings.md`.

**61 of 76 checks pass** (1 more for information only).

## Realism — 10 of 11 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ✅ | weather: Annual rain, mean (mm) | 2545.7 | 1,800-3,500 (hill-estate gauges) | reanalysis 1478 (biased low for mountain rain, as Phase 2 found) |
| ✅ | weather: Wet days per year | 147.9 | 110-190 (hill-estate gauges) | reanalysis 176 (biased low for mountain rain, as Phase 2 found) |
| ✅ | weather: Mean daily max temp (degC) | 25.2 | reanalysis 25.4 ±6% |  |
| ✅ | weather: Mean daily min temp (degC) | 17.1 | reanalysis 16.8 ±8% |  |
| ✅ | weather: Mean relative humidity (%) | 76.6 | reanalysis 75.0 ±8% |  |
| ✅ | coffee: clean coffee per hectare, 2026-27 | 613 | 400-1500 kg/ha |  |
| ✅ | black pepper, dry kg per vine | 0.61 | 0.3-1.5 |  |
| ✅ | areca, dry kg per palm | 3.01 | 1.5-4.5 |  |
| ✅ | milk per milking cow per day (herd mean) | 6.1 | 2.0-12.0 L |  |
| ✅ | honey per hive, the 2027 main flow (Jan-Apr) | 5.5 | 2.0-12.0 kg a year | 24 hives; most of a year's honey comes in this flow |
| ❌ | cherry picked per picker-day | 24.6 | 30-80 kg | AR 18.6, RB 33.7 |

## Pipeline — 6 of 6 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ✅ | readings delivered (incl. buffered and sent later) | 0.9993 | ≥ 99% | 583,960 readings scheduled; lost 0.07% |
| ✅ | readings in the database vs delivered | 583159 | ≈ 583,549 |  |
| ✅ | messages rejected by ingestion | 0 | 0 |  |
| ✅ | delivery delay, median (wall seconds) | 5.5 | ≤ 10 | 99th percentile 100 s (store-and-forward bursts); flagged late 1.1%; in estate time 165 min at 1800× |
| ✅ | scouting detections ingested vs made | 456800 | = 456,800 (answer key) |  |
| ✅ | scouting detections processed | 453120 | ≈ 456,800 |  |

## Twin — 6 of 9 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| — | reconciliation: inferred events matched or explained | 0.0 | info | unrecorded 19 |
| ❌ | twin: Cow weight (kg) inside its ±2σ | 0.708 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 3.68 on a typical 169; 130 entity-checks over 10 snapshots |
| ✅ | twin: Milk (L/day) inside its ±2σ | 1.0 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.2 on a typical 6.14; 40 entity-checks over 10 snapshots; above 99%: the ± could be tighter |
| ❌ | twin: Soil water (m³/m³) inside its ±2σ | 0.35 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.0207 on a typical 0.163; 100 entity-checks over 10 snapshots |
| ✅ | twin: Ripe + over-ripe cherry hanging (kg) inside its ±2σ | 0.86 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 160 on a typical 275; 150 entity-checks over 10 snapshots |
| ✅ | twin: Hive stores (kg) inside its ±2σ | 0.996 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.153 on a typical 0.722; 232 entity-checks over 10 snapshots; above 99%: the ± could be tighter |
| ✅ | twin: Hive strength (frames) inside its ±2σ | 0.905 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.266 on a typical 3.99; 232 entity-checks over 10 snapshots |
| ✅ | twin: sensor faults caught | 0 of 0 | ≥ 80% | no faults happened (none injected in this run) |
| ✅ | twin: alerts with no fault behind them | 0 | ≤ 5 |  |
| ❌ | twin: rust-sick bushes the per-plant twin found | 0.593 | ≥ 80% | pooled over 6 snapshots (45,073 sick bush-checks); people alone 7%; false alarms 5.5% |

## Forecasts — 12 of 15 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ✅ | Borer crossing 5% (Brier vs the truth) | 0.0036 | ≤ 1.6 × test, same months 0.0446 | 920 graded; whole-year test 0.0476 |
| ✅ | Hive stores (2 weeks) (MAE vs the truth) | 0.1012 | ≤ 1.6 × test, same months 0.0913 | 1840 graded; whole-year test 0.0446 |
| ❌ | Machine breakdown (30 days) (Brier vs the truth) | 0.0447 | ≤ 1.6 × test, same months 0.0244 | 2456 graded; whole-year test 0.0144 |
| ✅ | Milk (a week, per cow) (MAE vs the truth) | 0.1197 | ≤ 1.6 × test, same months 0.12 | 331 graded; whole-year test 0.119 |
| ❌ | Cherry ripening (a week) (MAE vs the truth) | 87.5037 | ≤ 1.6 × test, same months 35.5 | 4350 graded; whole-year test 32.2 |
| ✅ | Rust crossing 15% (Brier vs the truth) | 0.0 | ≤ 1.6 × test, same months 5.72e-05 | 376 graded; whole-year test 0.0321 |
| ❌ | Soil water (MAE vs the truth) | 0.0171 | ≤ 1.6 × test, same months 0.00291 | 6020 graded; whole-year test 0.00499 |
| ✅ | Rain (MAE vs the truth) | 0.366 | ≤ 1.6 × test 4.33 | 602 graded; district forecast 0.495 |
| ✅ | Rain: the twin beats the district forecast | 0.366 | < 0.495 |  |
| ✅ | Max temperature (MAE vs the truth) | 0.8879 | ≤ 1.6 × test 0.869 | 602 graded; district forecast 2.42 |
| ✅ | Max temperature: the twin beats the district forecast | 0.888 | < 2.423 |  |
| ✅ | Min temperature (MAE vs the truth) | 0.9303 | ≤ 1.6 × test 0.731 | 602 graded; district forecast 2.56 |
| ✅ | Min temperature: the twin beats the district forecast | 0.93 | < 2.562 |  |
| ✅ | Chance of rain (Brier vs the truth) | 0.0069 | ≤ 1.6 × test 0.0838 | 602 graded; district forecast 0.0571 |
| ✅ | Chance of rain: the twin beats the district forecast | 0.007 | < 0.057 |  |

## What-if — 5 of 6 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ❌ | cherry picked kg: what happened inside the truth range | 43231 | 44621-45509 (median 45230) | 45 days from 2027-01-14 |
| ✅ | cherry picked kg: what happened inside the belief range | 43231 | 40751-47539 (median 45127) | 45 days from 2027-01-14 |
| ✅ | milk l: what happened inside the truth range | 1134 | 1134-1134 (median 1134) | 45 days from 2027-01-14 |
| ✅ | milk l: what happened inside the belief range | 1134 | 1134-1134 (median 1134) | 45 days from 2027-01-14 |
| ✅ | honey kg: what happened inside the truth range | 0 | 0-0 (median 0) | 45 days from 2027-01-14 |
| ✅ | honey kg: what happened inside the belief range | 0 | 0-0 (median 0) | 45 days from 2027-01-14 |

## Cost — 3 of 5 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ✅ | wall seconds per estate day | 48.0 | ≤ 48 (keeps up at 1800×) |  |
| ❌ | falling behind the clock, worst (estate hours) | 9.7 | ≤ 6 | median 0.0 h; over 4 h in 15% of samples; 12 wall seconds of lag = 6 estate hours at 1800× |
| ❌ | memory, all processes, peak (MB) | 1890 | ≤ 1,024 (an e2-micro VM) | the always-free VM has 1 GB |
| ✅ | database growth per estate day (MB) | 6.9 | ≤ 80 (≤ 30 GB a year: the free VM's disk) | 2.5 GB a year at 1× |
| ✅ | cloud messages a month at 1× (GiB, compressed) | 0.02 | ≤ 10 (Pub/Sub free tier) | 6,236 readings and 5,111 detections a day |

## Live estate — 19 of 24 pass

| | Check | Value | Target | Note |
|---|---|---|---|---|
| ❌ | live: Cow weight (kg) inside its ±2σ | 0.45 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 6.17 on a typical 153; 20 entity-checks over 1 snapshots |
| ✅ | live: Milk (L/day) inside its ±2σ | 1.0 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.184 on a typical 5.74; 7 entity-checks over 1 snapshots; above 99%: the ± could be tighter |
| ✅ | live: Soil water (m³/m³) inside its ±2σ | 0.9 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.00478 on a typical 0.153; 10 entity-checks over 1 snapshots |
| ✅ | live: Ripe + over-ripe cherry hanging (kg) inside its ±2σ | 0.867 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 85.5 on a typical 60.8; 15 entity-checks over 1 snapshots |
| ✅ | live: Hive stores (kg) inside its ±2σ | 1.0 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.105 on a typical 0.829; 14 entity-checks over 1 snapshots; above 99%: the ± could be tighter |
| ✅ | live: Hive strength (frames) inside its ±2σ | 0.929 | ≥ 80% (not overconfident; 95% is ideal) | error (RMSE) 0.156 on a typical 1.31; 14 entity-checks over 1 snapshots |
| ✅ | live: sensor faults caught | 40 of 40 | ≥ 80% |  |
| ✅ | live: alerts with no fault behind them | 4 | ≤ 5 |  |
| ✅ | live: rust-sick bushes the per-plant twin found | 1.0 | ≥ 80% | pooled over 1 snapshots (7 sick bush-checks); people alone 0%; false alarms 26.8% |
| ✅ | Borer crossing 5% (Brier vs the truth) | 0.0668 | ≤ 1.6 × test, same months 0.0613 | 849 graded; whole-year test 0.0476 |
| ❌ | Hive stores (2 weeks) (MAE vs the truth) | 0.1929 | ≤ 1.6 × test, same months 0.0377 | 1356 graded; whole-year test 0.0446 |
| ❌ | Machine breakdown (30 days) (Brier vs the truth) | 0.0411 | ≤ 1.6 × test, same months 0.0186 | 2455 graded; whole-year test 0.0144 |
| ✅ | Milk (a week, per cow) (MAE vs the truth) | 0.0886 | ≤ 1.6 × test, same months 0.12 | 506 graded; whole-year test 0.119 |
| ✅ | Cherry ripening (a week) (MAE vs the truth) | 59.0846 | ≤ 1.6 × test, same months 44 | 4350 graded; whole-year test 32.2 |
| ✅ | Rust crossing 15% (Brier vs the truth) | 0.0007 | ≤ 1.6 × test, same months 0.00616 | 224 graded; whole-year test 0.0321 |
| ❌ | Soil water (MAE vs the truth) | 0.0126 | ≤ 1.6 × test, same months 0.00354 | 6020 graded; whole-year test 0.00499 |
| ✅ | Rain (MAE vs the truth) | 1.2506 | ≤ 1.6 × test 4.33 | 602 graded; district forecast 0.938 |
| ❌ | Rain: the twin beats the district forecast | 1.251 | < 0.938 |  |
| ✅ | Max temperature (MAE vs the truth) | 0.7256 | ≤ 1.6 × test 0.869 | 602 graded; district forecast 2.39 |
| ✅ | Max temperature: the twin beats the district forecast | 0.726 | < 2.393 |  |
| ✅ | Min temperature (MAE vs the truth) | 0.6946 | ≤ 1.6 × test 0.731 | 602 graded; district forecast 2.55 |
| ✅ | Min temperature: the twin beats the district forecast | 0.695 | < 2.552 |  |
| ✅ | Chance of rain (Brier vs the truth) | 0.031 | ≤ 1.6 × test 0.0838 | 602 graded; district forecast 0.0593 |
| ✅ | Chance of rain: the twin beats the district forecast | 0.031 | < 0.059 |  |
