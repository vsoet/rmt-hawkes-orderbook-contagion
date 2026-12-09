# Nasdaq session extension: results

The original archive was replayed from **09:35–16:00 ET** using **30 names** and the same chronological split. This produced **9,190** paired five-second observations across **2** primary held-out sessions (2019-12-30, 2020-01-30). The highest training-defined excitation quartile contains **1,402** holdout observations. Pooled 99% expected shortfall uses **92** scored observations per primary comparison; adjacent intervals are dependent and do not increase the number of held-out days.

- **Lowest net RMS among validation-selected policies:** Sample covariance, 0.822 bp.
- **Paired comparison at identical spread multiplier 0.04:** directional Hawkes + RIE 0.840 bp versus plain RIE 0.858 bp. Corresponding pooled expected shortfall: 3.411 versus 3.409 bp.
- **What the model can identify:** using signed changes at the best quote, plus printable executions, tests whether directional excitation is informative in these particular tapes. It does not establish exogenous order-flow toxicity or a causal effect on market-wide correlation.

[Aggregate explorer](session-explorer.html) · [Replay inputs and provenance](SESSION_DATA.md) · [Study methods](FREE_SESSION_METHODS.md) · [Machine-readable aggregate results](session-summary.json)

### Primary holdout: validation-selected L1 policies and legacy controls

| Method | Spread multiplier | Net RMS (bp) | 99% ES (bp) | Scored costs (bp) | Mean turnover |
|---|---:|---:|---:|---:|---:|
| Sample covariance | 0.16 | 0.822 | 3.294 | 101.144 | 1.200% |
| Activity + RIE | 0.16 | 0.827 | 3.295 | 33.927 | 0.405% |
| Unsigned Hawkes + RIE | 0.16 | 0.827 | 3.295 | 33.927 | 0.405% |
| Ledoit–Wolf | 0.16 | 0.827 | 3.278 | 40.017 | 0.466% |
| MP clipping | 0.16 | 0.827 | 3.309 | 98.064 | 1.120% |
| Unmarked directional + RIE | 0.16 | 0.833 | 3.297 | 31.399 | 0.373% |
| Directional Hawkes + RIE | 0.16 | 0.833 | 3.297 | 31.432 | 0.373% |
| Stieltjes RIE | 0.04 | 0.858 | 3.409 | 217.953 | 2.603% |
| Ledoit–Wolf | Legacy quadratic | 0.891 | 3.701 | 1,969.446 | 16.414% |
| Directional Hawkes + RIE | Legacy quadratic | 0.897 | 3.704 | 2,134.217 | 18.222% |
| Sample covariance | Legacy quadratic | 0.903 | 3.727 | 2,089.981 | 17.076% |
| MP clipping | Legacy quadratic | 0.903 | 3.732 | 2,071.791 | 16.846% |
| Stieltjes RIE | Legacy quadratic | 0.906 | 3.736 | 1,986.837 | 17.154% |
| Equal weight | 0 | 1.024 | 3.989 | 1.170 | 0.009% |


### Matched days, identical spread multiplier

| Date | Paired intervals | RIE net RMS (bp) | Directional Hawkes + RIE net RMS (bp) |
|---|---:|---:|---:|
| 2019-12-30 | 4,595 | 0.525 | 0.524 |
| 2020-01-30 | 4,595 | 1.093 | 1.066 |

Excitation bins, from lowest to highest: 3,273, 2,106, 2,409, 1,402.

At spread multiplier 0.04 in the highest excitation quartile, directional Hawkes + RIE recorded 1.399 bp net RMS versus 1.460 bp for RIE, on 1,402 paired intervals. Expected shortfall here uses 15 intervals per policy.

### Later replication (not pooled with the primary study)

On 2021-07-13, 2021-08-13, the already frozen policies at a common spread multiplier of 0.04 scored 9,190 paired observations. Directional Hawkes + RIE recorded 0.471 bp net RMS versus 0.471 bp for plain RIE. Stationarity and cross-market transfer were not established.

On 2021-07-13, net RMS was 0.577 bp with directional Hawkes and 0.579 bp with plain RIE. On 2021-08-13, net RMS was 0.332 bp with directional Hawkes and 0.331 bp with plain RIE. Pooled 99% expected shortfall was 1.933 bp versus 1.926 bp, based on 92 tail intervals per policy. The five-second intervals are serially dependent; the two dates are a replication check, not an inference sample.

[Session coverage and source checks](session-replay-audit.json).

### Native C++ and Python interface

In matched, allocation-guarded synthetic runs, native median improved from 79.336 to 55.403 µs. The strict 45 µs target did not pass. This timing excludes the Python binding and directional model; VM scheduling affected tail timings. [Native benchmark](session-native-timing.json).

On 94 recorded opening-study windows of width 60 seconds across 2 sessions, matched native-vs-Python maximum weight differences were 7.77e-16 (quadratic) and 7.09e-15 (L1). This is kernel/allocator parity from matched holdings; full-session and whole-strategy native parity are not verified.
