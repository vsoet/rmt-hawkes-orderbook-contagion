# RMT + Hawkes Order-Book Contagion

Can covariance cleaning and a causal order-flow excitation signal improve out-of-sample hedging on recorded multi-asset limit order books after realistic costs?

**Status: verified local parser pilots.** Nasdaq ITCH and LOBSTER samples were checked locally. No market-data records are included, and no model or held-out benchmark has run. See the [pilot setup](docs/DATA_PILOT.md) and [working plan](docs/WORKING_PLAN.md).

- `cpp/`: C++17/Eigen engine, bindings, and native tests.
- `python/rhoc/`: data adapters, experiments, and plots.
- `configs/`, `docs/`, `reports/`: settings, methodology, and technical note.
- `website/`: future research portal and eigenvalue explorer.
- `data/`: local-only market records and derived bars; not tracked.

Research only, not a live trading system or a profitability claim.
