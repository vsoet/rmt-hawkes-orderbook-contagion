# Free opening-window study

**Scope.** Nasdaq's [official Historical TotalView-ITCH sample directory](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/) lists seven downloadable binary sessions. Other displayed dated entries are checksum sidecars without data links. This zero-cost panel is sparse and single-venue. It cannot stand in for the initially proposed 25 consecutive sessions, a consolidated order book, or a predeclared macro-event study.

## Frozen split and provenance

The chronological split in `configs/free_opening_study.json` is 3 training / 2 validation / 2 held out. A 09:30–09:35 Eastern opening slice is used on every day. The study downloads bounded prefixes, checks HTTP byte ranges, reconstructs all displayed levels on the chosen names, and refuses a date without both the Nasdaq open marker and the complete intended window. A prefix hash identifies exact local input bytes, not the upstream full file. Date membership is fixed independently of any holdout outcomes. Any name filter uses only training-day BBO coverage. Deferred data are scored only after model and parameter estimates are saved. The original January 2019 development date is training only.

## Causal data path

The [Nasdaq ITCH 5.0 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification.pdf) defines the message fields. Quote states use updates strictly before the bar edge; exact-edge events enter the next bin. This is exchange timestamp chronology, not a measurement of locally received or tradable latency. Reject invalid, crossed, halted, or over-30-second-unchanged displayed book states using the order-mutation clock as a freshness proxy. Aggregate displayed-printable execution counts, and compute top-of-book order-flow imbalance for audit. The tested covariance model uses log midquote returns, not OFI covariances; the Hawkes fit uses visible executions, not inferred trade aggression or the full distribution of dark flow.

## Covariance methods and Hawkes gate

At each decision, use 60 trailing one-second log returns and standardize by in-window sample standard deviations (floored). Compare the sample estimator to Ledoit–Wolf, trace-preserving MP bulk clipping, and a smoothed Stieltjes RIE plug-in. For dimension p and window size T, q=p/T, unit-variance MP edges are (1 +/- sqrt(q)) squared. The bulk is an idealized benchmark, not an independence test. The RIE uses m(z)=mean(1/(lambda-z)), z=lambda+i*eta, and an eigenvalue correction lambda/abs(1-q-q*z*m(z))^2, with floors and trace normalization. Restore original marginal volatility units. The result is a finite-sample plug-in, not an oracle.

The excitation model is a **one-second binned, exponential-history Poisson approximation to Hawkes**, not an exact continuous-time likelihood. Fit a nonnegative cross-excitation matrix and positive basal rates in training, with ridge penalty and stability rescaling if the branching radius exceeds 0.95. Reset the history per day. The fitted radius is constant; the regime feature is causal time-varying excess intensity. Compare it to raw decayed execution activity. Above training quantiles, add a nonnegative, bounded lift along the raw leading correlation mode while preserving PSD. Train Hawkes parameters only on training, select decay, threshold quantile and RIE bandwidth on validation, and reuse a common RIE bandwidth and normalization across estimators for test. No claim of causal cross-asset contagion is made.

## Portfolio scoring and limitations

Compare equal weight, sample, LW, MP, RIE, activity-gated RIE, and Hawkes-gated RIE. Every five seconds, solve a deterministic, fixed-iteration projected-gradient minimum-variance problem with long-only weights, 15% per name, and a quadratic turnover penalty. Mark previous holdings at the signal time, set the target, then assume execution one second later. Charge half-spread plus 0.10 bps per unit of absolute traded weight. This models a small price-taking fill; it excludes order queues, market impact and rejection risk, and is not an executable live strategy. Score five-second net returns after the modeled fill. Missed quotes are not zero returns. Initialize each day at equal weights; combined drawdown is on the concatenated opening intervals only, not continuous across intervening hours or days.

Headline metric is unannualized five-second net RMS (basis points). Report gross RMS, costs, turnover, pooled 99% expected shortfall and exact tail sample count. Two holdout dates do not support statistical inference about broader markets. With very few tail observations, ES is descriptive and does not establish tail-risk protection. Regimes compare like-for-like intervals classified by the same frozen excitation signal.

## Reproduce locally

Use a no-account download only. Keep exchange records and reconstructible outputs inside untracked data/. Require sufficient disk space for the bounded compressed prefixes.

```bash
python -m pip install -r requirements-study.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python python/rhoc/data/free_download.py
python python/rhoc/data/open_panel.py
python -m unittest -v test_itch_pilot test_opening_study
python python/rhoc/experiments/opening_study.py
cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
```

Research outputs under data/derived include full audit metadata, chronological checksums, test results, and frozen parameters. The public companion provides only research summaries and a synthetic educational visual, not archive files, per-event prices, depth, bars, or live or historical replay exports.
