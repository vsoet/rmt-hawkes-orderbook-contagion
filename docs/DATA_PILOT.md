# Real data pilot and release boundary

- Free pilot: Nasdaq's official January 30, 2019 TotalView-ITCH 5.0 sample. The [Nasdaq FAQ](https://classic.nasdaqtrader.com/Content/TechnicalSupport/FAQs/ITCH_FAQ.pdf#page=4) links the original [sample directory](https://emi.nasdaq.com/ITCH/Nasdaq%20ITCH/). Replay development is local only; raw files and generated quotes live under Git-ignored data/. A compressed byte prefix is not a complete session and cannot substitute for a holdout.
- Proposed full source: Databento historical XNAS.ITCH MBO, regular session, AAPL, MSFT, AMZN, SPY, QQQ, IWM, starting with one reference session for a cost quote. This is a single Nasdaq venue, not NBBO. Inspect the [feed specification](https://databento.com/docs/datasets/xnas-itch) and verify symbol coverage. The [historical quote method](https://databento.com/docs/api-historical/metadata/metadata-get-cost?lang=python) needs an authenticated historical client. No paid order, subscription, or spending is authorized.
- The [Databento terms](https://databento.com/legal/terms-of-use) refer to both the user agreement and the third-party data terms. Do not infer public redistribution rights from downloadable sample access or historical access. Keep raw ticks, reconstructed books, timestamped bars, and any real-data replay assets out of the public repo until explicit rights are established for those exact artifacts. No permission request was sent.

## Reproduce locally

Python 3.11+; no third-party Python packages. Run from the repository root.

1. Download the Nasdaq 2019-01-30 sample, or its first 134,217,728 compressed bytes, into ignored `data/raw/`. If using a range, verify HTTP 206 and the Content-Range before treating it as a prefix. The pilot replays 08:00–08:05 Eastern; it stops at the requested time and does not validate a full archive.
2. Download the 2012-06-21 level-one AAPL, AMZN, GOOG, INTC and MSFT [LOBSTER sample ZIPs](https://php.lobsterdata.com/info/DataSamples.php) unmodified into `data/raw/lobster/`. The regular-session pilot selects 09:30–10:30 Eastern.

```powershell
python -m unittest -v test_itch_pilot
python python/rhoc/data/itch_pilot.py data/raw/nasdaq-20190130-prefix.gz.part --out data/derived/itch-pilot --start 08:00:00 --end 08:05:00 --allow-prefix
$archives = @(Get-ChildItem -LiteralPath 'data/raw/lobster' -Filter '*.zip' | Sort-Object Name | ForEach-Object FullName)
python python/rhoc/data/lobster_pilot.py @archives --out data/derived/lobster-pilot
```

Do not use `--allow-prefix` for a supposedly complete archive. The bar uses the last quote state strictly before the boundary; events exactly at the boundary go into the next bin. The two inputs cover different dates and are development fixtures, not a cross-vendor comparison or held-out evidence. Raw and derived market records and local audits are not distributed here.
