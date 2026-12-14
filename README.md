# RMT + Hawkes Order-Book Contagion

Can covariance cleaning and a causal order-flow excitation signal improve out-of-sample hedging on recorded multi-asset limit order books after realistic costs?

**Status: completed zero-cost opening-window study.** Seven free Nasdaq sample sessions, a 3/2/2 chronological split, 30 names and 94 held-out five-second intervals. Ledoit–Wolf led the net-risk comparison; the Hawkes gate did not improve pooled net RMS versus RIE. See the [project site](https://vsoet.github.io/rmt-hawkes-orderbook-contagion/), [methods and reproduction](docs/FREE_OPENING_METHODS.md), and [working note](docs/technical-note.pdf). This does not complete the original 25-session macro benchmark. No raw or reconstructible market records are included.

**Full-session extension.** Seven audited sessions, 9,190 paired held-out five-second intervals, and 92 pooled 99% tail observations per comparison. At the same spread penalty, directional Hawkes + Stieltjes RIE recorded 0.840 bp net RMS versus 0.858 bp for plain RIE; sample covariance led the validation-selected policies (0.822 bp). See the [results](docs/SESSION_RESULTS.md), [methods](docs/FREE_SESSION_METHODS.md), and [aggregate explorer](https://vsoet.github.io/rmt-hawkes-orderbook-contagion/session-explorer.html). Two held-out dates limit what this says about repeatability.


**Independent 2025 follow-up.** Signed Hawkes did not improve pooled risk at observed spreads or the held-out volatility forecast beyond observable activity. Sample covariance remains the baseline. See the [matched-cost results and assumptions review](https://vsoet.github.io/rmt-hawkes-orderbook-contagion/independent-follow-up.html).

- `cpp/`: C++17/Eigen engine, bindings, and native tests.
- `python/rhoc/`: data adapters, experiments, and plots.
- `configs/`, `docs/`, `reports/`: settings, methodology, and technical note.
- `website/`: future research portal and eigenvalue explorer.
- `data/`: local-only market records and derived bars; not tracked.

Research only, not a live trading system or a profitability claim.

## Desk benchmark extension

[Causal inventory hedge replay and reproduction guide](experiments/desk/README.md). Synthetic verification complete; the new empirical test is pending authorized market data.
