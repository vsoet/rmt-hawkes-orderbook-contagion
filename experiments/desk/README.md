# Desk benchmark: causal equity inventory hedging

**Status: offline implementation and synthetic verification; no new empirical ranking.** The existing Nasdaq studies are unchanged. This extension asks whether fitted excitation improves a fixed stock inventory hedge after the same execution costs and delays. It does not submit orders.

## Run the synthetic verification

In PowerShell from the repo root (Python 3.11+, numpy, scipy and scikit-learn; tzdata supplies America/New_York on Windows):

    $env:PYTHONPATH = (Resolve-Path experiments/desk).Path
    python -m unittest discover -s experiments/desk -v
    python -m desk_fixture path/to/new-local-qa
    python -m desk_run freeze path/to/new-local-qa/config.json path/to/new-local-qa/local-input path/to/new-local-qa/frozen.json
    python -m desk_run run path/to/new-local-qa/config.json path/to/new-local-qa/local-input path/to/new-local-qa/frozen.json path/to/new-local-qa/results-local

Expected smoke-test label: SYNTHETIC_QA_ONLY. The fixture uses 4 training, 2 validation and 20 untouched synthetic sessions. The same 20 complete in the base, tight spread, wide spread, extra delay, shallow depth and combined adverse scenarios. Timings are host-specific. Do not present synthetic P&L as a market result.

## Authorized market inputs

Alpaca's [Market Data FAQ](https://docs.alpaca.markets/us/docs/market-data-faq) documents authenticated access to historical SIP with an end timestamp at least 15 minutes old without a paid subscription. Actual entitlement, exact size units, and calendar coverage still require a training-only pilot. Use [authorized historical quotes](https://docs.alpaca.markets/us/reference/stockquotes-1) and trades. Keep raw data, credentials and timestamped ledgers local; [Alpaca prohibits redistribution of its API data](https://alpaca.markets/support/redistribute-alpaca-api). Confirm aggregate permissions before releasing empirical results. The [official Nasdaq sample listing](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/) offers scattered single-venue files, not the proposed consecutive consolidated calendar. Page review found 23 gzip links including non-session/ambiguous names; this is not 23 newly usable sessions.

For an authorized local three-session pilot, set the Alpaca data credentials in your own process environment, never in a file tracked by Git, and run:

    python -m desk_acquire path/to/authorized-config.json path/to/private-input --training-sessions 3

The loader asks only the old historical SIP endpoints. It does not open an account, buy data, send trades or request the holdout. A full evaluation needs separately authorized data collection plus an audited calendar. The input contract is one YYYY-MM-DD.json per session: date, provenance, first_edge in UTC RFC3339, quotes and trades dictionaries keyed by symbol. Each quote has t, bp, ap, bs, as; trade entries are sorted eligible UTC timestamp strings. Local config contains provenance (authorized-local-sip or synthetic), ordered distinct symbols (stock names then 1–3 ETFs), stocks (stock count), steps (1801 for US 09:30–10:00 ET), lookback, shares_per_unit, and disjoint increasing train/validation/holdout dates. Live intake must validate trade conditions, quantity units and opening coverage; the training-only downloader currently tallies reported prints, without a venue/condition filter. Point-in-time universe and eligibility rules are not established by the toy fixture.

## What is held constant

- Same fixed initial share inventory, short-only ETF optimizer, turnover proxy, position limits and execution scenarios for all covariance variants. The unhedged arm holds inventory only. Integer orders are frozen before the delay; buys and sells cross displayed NBBO only, capped by displayed shares and stress factor. Remainders are canceled. Nothing is inferred about queue position, counterfactual market impact, borrow or book walking. Caps are imposed on target exposures at decision marks, not promised under price drift or mixed partial fills.
- Strict timestamp edges, nanosecond input, trailing-only covariance. Missing or stale whole-portfolio marks exclude that paired session; missing fill quotes cancel individual orders, while inventory remains. Nonflat closes are retained and counted; the smoke run is not a guarantee that liquidation succeeds. Reports separate gross mark-to-market, execution cost and net loss. Private ledgers include submitted, filled and rejected shares.
- Sample covariance, Ledoit–Wolf, RIE, and RIE gates using ordinary activity, separately fitted aggregate activity, diagonal excitation and full excitation. The scalar full-Hawkes signal is exactly xᵀAᵀ1. It only tests whether that fit's column-sum weights help, not whether network topology itself contains information. Calibration uses training only and a common validation rule; changing configuration, implementation or development inputs after freeze invalidates replay.
- Report mean per-session net RMS, pooled RMS and fractional-tail ES, turnover, execution costs, unliquidated positions and paired block-bootstrap lower bounds against the 2% hurdle. Sequence blocks require enough sessions; no interval-i.i.d. inference. Per-method timing includes a shared covariance-batch calculation and is not an isolated kernel audit. The tool does not auto-promote a model: economic, coverage, regime, robustness and power gates must also be reviewed before any market conclusion.
