# Full regular-hours Nasdaq sample: directional flow and cost-aware covariance allocation

This is a retrospective, single-venue covariance risk experiment. It does not model queue position, spread capture, market impact, routing, auction fills, or live profits. The date split is chronological. Only the original three training archive sessions fit the model; two validation dates select settings; the original two held-out dates supply the primary comparison. Any later 2021 replication is frozen out-of-period evidence, not pooled into the primary study.

## Sample and causal clock

The study covers **09:35–16:00 U.S. Eastern time** on each accepted session. The replay builds books from prior exchange messages so that the 09:35 state is not initialized to an empty book. Quotes, message counts and order-flow statistics in each one-second bin use events strictly before that bin's right edge. A displayed-book mutation freshness gate and valid non-crossed bid/ask checks filter quotes; this is a conservative book-state proxy, not a direct measure of feed latency. The primary symbol universe is frozen by training quote coverage (at least 97% on each training session).

A signal is generated every five seconds on a shared clock and requires full quote coverage over the **longest** covariance lookback (120 seconds for 30 symbols), independent of the estimator and window ratio. A target calculated at that edge is filled, hypothetically, at the quote one second later. Missing fill quotes skip the order; a missing terminal quote skips scoring the interval. The terminal quote is five seconds after fill. Holdings carry through missed or unscored intervals; the remaining scored window returns are not a continuous executable daily ledger. Each fill charges modeled half-spread at the fill quote plus 0.10 bp times the total absolute weight change. Entries initially assume a frictionless equal-weight position at session start. This is not an execution-cost audit.

The sample has many more intraday observations than the five-minute opening study, but the two primary test dates are still only **two date-level clusters**, with dependence across nearby intervals. A 99% expected-shortfall (ES) statistic averages the worst ceiling(0.01 × n) net returns with a sign reversal; its tail count is not an independent sample size. Per-date rows are shown rather than asserting significance from thousands of adjacent seconds. No 25-session, single-asset causal, or macro-announcement claim is made.

## From raw messages to directional excitation

For each symbol, best bid and ask prices and displayed sizes define signed **single-level, top-of-book OFI**. At an individual book update, with best bid `b` and size `Q`, and best ask `a` and size `S`, the increment is

```
e = [b_new ≥ b_old] Q_new - [b_new ≤ b_old] Q_old
  - [a_new ≤ a_old] S_new + [a_new ≥ a_old] S_old.
```

Positive and negative changes are counted **before** one-second aggregation; gross marks sum `max(e,0)` and `max(-e,0)` separately. This captures both directions even when they cancel in net OFI. A change can reflect additions, removals, or an execution; it is not labeled a verified liquidity sweep or a trade. Visible printable resting-order execution counts form a distinct channel and can overlap with OFI changes. Hidden liquidity and the consolidated book are not observed.

The directional Poisson quasi-likelihood uses three response counts: executions, positive OFI changes, and negative OFI changes, aggregated over selected names. Nonnegative `log1p` transforms of the gross OFI shares (divided by training-only positive medians) are **covariates, not Poisson counts**. For each decay \(d\), compute lag histories \(h_{t+1}=d h_t+(1-d)x_t\), reset by session. For a channel \(j\) the fitted count mean is \(\mu_{j,t}=c_j b_j(t)+\sum_l K_{jl}h_{lt}\), with nonnegative excitation weights; \(b_j(t)\) is the training-only half-hour clock profile, normalized by the training channel mean and linearly interpolated between band centers. The half-hour denominator also scales the causal pressure score. These adjustments reduce simple time-of-day confounding, but they do not identify endogenous contagion.

The marked pressure score is the sum of predicted next-bin excess rates divided by the matching training-only clock total, times one plus the absolute imbalance between the clock-normalized positive and negative excess rates as a fraction of their sum. This rewards one-sided rather than balanced flow at equal aggregate pressure. The unsigned execution-only fit and unmarked three-count-channel fit distinguish added OFI marks from additional count directions; the activity-only EMA is also tested. Decay is chosen on normalized validation count deviance for each model. The training 75th percentile of each pressure score determines that model's gate. Diagnostic quartiles use **marked** pressure cutoffs frozen on training data, so held-out quartile counts need not be equal. These are directional proxies and a one-second binned Hawkes approximation, not an exact continuous-time marked-likelihood fit.

Pooling counts across names tests a market-wide pressure signal; the three-channel coefficients do not estimate asset-to-asset transmission or identify causal sweeps.

The spectral radius published for each model is that of its fitted count-to-count matrix (raised to no time-varying transformation). It is constant. If it exceeds 0.95 before the cap, the block is scaled to 0.95 and an intercept adjustment restores the overall training-rate anchor. The count block of a marked regression is not the full stochastic branching kernel when marks respond to counts; its radius alone neither proves stationarity of the marked system nor changes with market stress.

## Covariance, allocation and validation

Estimate sample correlation from trailing standardized one-second log returns; retain a tiny variance floor and regularizer. Compare sample covariance, Ledoit–Wolf shrinkage, trace-preserving Marchenko–Pastur bulk clipping, and a plug-in trace-normalized Stieltjes RIE at a fixed bandwidth. The MP bounds are `(1±sqrt(p/T))²`; the empirical bulk fraction is descriptive, not an iid goodness-of-fit test. The Hawkes gate modifies only the fixed RIE estimate: above a causal threshold it restores 75% of the nonnegative difference between the raw and cleaned leading-mode eigenvalue, converted back to covariance units and added as a positive semidefinite rank-one term. Compare actual `p/T` for windows rounded to target `{0.25,0.50,0.75}`, with `0.50` the primary ratio.

For signal-time drifted weights \(v\), covariance estimate \(C\), average variance \(s=\max(\operatorname{tr}(C)/p,10^{-16})\), and normalized signal-time execution proxy \(c_i=(\text{half-spread fraction}_i+10^{-5})/\sqrt{5s}\), solve

\[
\min_{0\le w_i\le 0.15,\;\sum_i w_i=1}
\; \tfrac12 w^\top(C/s)w+\lambda\sum_i c_i|w_i-v_i|.
\]

The L1 term introduces a score-dependent no-trade band; it is not an assumed proof of lower risk. The proximal operator applies shifted, piecewise-linear shrinkage around each \(v_i\), clamps to the box, and solves the remaining sum constraint in a scalar monotone equation. The numerical policy uses accelerated projected/proximal gradient with a restart check, a fixed iteration cap, and a reported final proximal displacement. Optimization uses **signal** spreads and holdings, transaction scoring uses **fill** spreads and drifted holdings. A signal-level no-trade target can entail a small fill-time trade after drift. The previous uniform L2 penalty and 22-step projected-gradient comparator is also run at the primary ratio on the same dates. Its gross and net score can reflect genuine volatility differences as well as costs; the comparison does not isolate the sole cause of underperformance.

Penalty candidates are fixed in configuration. One value per estimator is chosen by pooled validation net RMS, with smaller penalties breaking ties. Matched penalty comparisons at fixed multipliers (including 1.0) use exactly the same dates and eligible intervals. The browser frontier is a **held-out diagnostic**, not a tuning rule. It reports only aggregated net RMS, mean two-sided turnover per scored interval, trading cost and average MP bulk fraction; cells below 100 common scored intervals are suppressed.

## Reproduction

From the repository root, first follow the archive streaming and private-panel commands in the README. The existing study dependencies work for the scalar reference; Numba 0.63.1 and llvmlite 0.46.0 are optional speedups, strongly recommended for the multi-policy full-session replay.

```bash
python -m pip install -r requirements-study.txt
python -m pip install numba==0.63.1 llvmlite==0.46.0
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest test_session_study -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python python -m rhoc.experiments.session_study --workers 3 --freeze-only
# Scoring checks the saved fit against source, configuration, and training / validation panel hashes.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=python python -m rhoc.experiments.session_study --workers 3 --reuse-frozen
# Add --supplemental to the scoring call when the two later archive dates have been replayed.
```

Keep source tapes, time-indexed panels, and fitted model/freeze JSON private. The aggregate diagnostics JSON contains neither symbol-level records nor time series. The software and outputs do not confer any third-party market-data rights.
