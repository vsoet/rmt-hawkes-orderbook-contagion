# Working plan

Milestone dependencies govern the work; calendar estimates are not commitments.

1. **Choose and verify a dataset.** Confirm rights, timestamps, event fields, quote history, and multi-asset coverage. Do not treat trade-only data as a reconstructed order book.
2. **Ingest and lock chronological splits.** Normalize messages, align causal 1-second and 5-second bars, handle halts and auctions, and record coverage and train/validation/test checksums.
3. **Build Python references.** Compare sample covariance, Ledoit–Wolf, Marchenko–Pastur clipping and rotationally invariant cleaning on common inputs.
4. **Fit a Hawkes model on training data.** Check compensator residuals, compare excitation against simpler activity signals, and test causal PSD-preserving covariance blending.
5. **Verify the native C++17/Eigen path.** Build rolling buffers, covariance cleaning and constrained hedging; audit numerical parity, allocation and latency. Sub-50 us is a target, not a result.
6. **Run locked held-out tests.** Report realized risk, 99% expected shortfall with support counts, drawdown, turnover and net costs by predefined regime. Do not assume the adaptive method wins.
7. **Prepare publication artifacts.** Write the technical note and interactive explorer. Publish derived assets only if authorized and data permissions allow.

Headline empirical claims require recorded multi-asset data. Synthetic fixtures may verify algorithms but cannot substitute for those results.
