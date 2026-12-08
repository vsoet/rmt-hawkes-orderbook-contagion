# RMT + Hawkes Order-Book Contagion

Can covariance cleaning and a causal order-flow excitation signal improve out-of-sample hedging on recorded multi-asset limit order books after realistic costs?

**Status: completed zero-cost opening-window study.** Seven free Nasdaq sample sessions, a 3/2/2 chronological split, 30 names and 94 held-out five-second intervals. Ledoit–Wolf led the net-risk comparison; the Hawkes gate did not improve pooled net RMS versus RIE. See the [project site](https://vsoet.github.io/rmt-hawkes-orderbook-contagion/), [methods and reproduction](docs/FREE_OPENING_METHODS.md), and [working note](docs/technical-note.pdf). This does not complete the original 25-session macro benchmark. No raw or reconstructible market records are included.

- `cpp/`: C++17/Eigen engine, bindings, and native tests.
- `python/rhoc/`: data adapters, experiments, and plots.
- `configs/`, `docs/`, `reports/`: settings, methodology, and technical note.
- `website/`: future research portal and eigenvalue explorer.
- `data/`: local-only market records and derived bars; not tracked.

Research only, not a live trading system or a profitability claim.
