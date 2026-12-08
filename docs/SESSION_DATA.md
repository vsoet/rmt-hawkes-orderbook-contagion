# Nasdaq session replay and data provenance

The input is the [official Historical TotalView-ITCH directory](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/). No account, commercial subscription, or paid download is needed. The exact archive names, listed byte sizes, symbol universe and chronological roles are in [the replay configuration](https://github.com/vsoet/rmt-hawkes-orderbook-contagion/blob/main/configs/free_session_data.json). The seven original archives are the primary comparison; the two identifiable 2021 archives are a separate, later replication, never a source of training or validation. Dates are not contiguous and the archive is not a random sample.

From a checkout, after installing `requirements-study.txt`:

```bash
python python/rhoc/data/session_archive.py
python python/rhoc/data/session_archive.py --workers 2 --days 2021-07-13 2021-08-13
python -m unittest test_session_archive test_opening_study test_itch_pilot
```

To use the optional accelerated framing path, install `numba==0.63.1` and `llvmlite==0.46.0` and pass `--fast`. In the independent 2019-08-30 opening replay both paths parsed 14,309,253 messages and produced identical arrays for every quote, count, OFI and timestamp field. The accelerated path conservatively emits system and selected messages plus the first record in each nonempty second.

The browser also hosts the [existing five-minute opening study](FREE_OPENING_METHODS.md); that result is a different experiment and is not overwritten by the full-session revision.

## Boundaries and verification

One exchange-local sample panel spans 09:35:00–16:00:00 ET (23,100 one-second intervals). Read from byte zero to reconstitute outstanding orders, including those submitted before 09:35. Ordered HTTP byte ranges feed gzip decompression without storing whole archives. An optional exact saved prefix accelerates this step. Each fetched range must match its requested bounds and the frozen archive length. Gzip is read only through the close marker; the per-run hash covers the compressed prefix delivered to the reader, not an independently verified whole-file MD5. Timestamp reversals, truncated frames and missing market open/close markers fail the panel. All book mutations have exchange timestamps, and an event stamped on a right edge belongs to the next bin. The terminal price is therefore the displayed touch immediately **before** 16:00, not a closing-auction fill. The market-hours event codes and fields are defined in [Nasdaq’s ITCH 5.0 specification](https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHSpecification_5.0.pdf#page=3).

Quotes require trading status, a non-crossed two-sided book and a recent displayed-order mutation (maximum 30 seconds). That criterion is not true feed freshness. Invalid, stale, halted or missing quotes remain missing. A timestamp printed during ingestion refers to the exchange clock, not the age of downloadable data.

## Directional inputs

- Quote OFI uses the **best** bid and ask and their displayed sizes, not multiple depth levels. At each eligible transition, changes at equal prices are signed queue increments; a better bid or a worse ask contributes positively, a worse bid or better ask negatively. The two directions aggregate **before** bin-level netting.
- Positive and negative OFI magnitudes are nonnegative marks in shares, not independent point-process event counts. Positive and negative OFI event counts are incremented once per nonzero best-quote change; their magnitudes obey `ofi_pos - ofi_neg = ofi`.
- The visible printable-execution count is tracked separately. For a visible resting order whose side is known, an ask execution indicates buyer aggression and a bid execution indicates seller aggression. The two counts sum to visible printable executions; hidden and off-venue executions are not inferred.
- A single message can contribute to OFI and execution count. The channels represent overlapping observables, not independent arrivals, and a directional flow feature is not itself proof of toxicity or causation.

Raw archives, compressed prefixes, reconstructed order books, per-symbol bins, fitted inputs and timestamped diagnostics stay under ignored `data/`. The site publishes only source code, aggregate tables and higher-level model diagnostics. This is a historical single-venue research replay, not a live fill or trading-performance claim.
