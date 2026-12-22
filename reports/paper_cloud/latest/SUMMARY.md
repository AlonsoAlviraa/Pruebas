# Paper cloud multi-strategy — `2026-12-22`

**Window:** 2026-04-06 → 2026-12-21 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **11.01%** · Equal-weight names B&H **10.94%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 15.26% | +4.25% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 11.18% | +0.17% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 0.87% | -10.14% | 50.0% | 1.27 | 20 | 20 | no |
| 4 | `S05_topk_no_ext` | `no_extension` | 0.47% | -10.54% | 44.4% | 1.15 | 18 | 18 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.31% | -10.70% | 37.9% | 1.14 | 29 | 29 | no |
| 6 | `S02_no_extension` | `no_extension` | 0.01% | -11.00% | 39.3% | 1.02 | 28 | 28 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -1.11% | -12.12% | 39.0% | 0.80 | 41 | 41 | no |
| 8 | `S01_baseline_trend_mom` | `trend_mom` | -1.24% | -12.25% | 37.5% | 0.75 | 48 | 48 | no |
| 9 | `S03_pullback` | `pullback` | -1.45% | -12.46% | 22.7% | 0.60 | 22 | 22 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.48% | -13.49% | 33.3% | 0.29 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S05_topk_no_ext`: stop=12, time_stop=6
- `S10_defensive_no_ext`: stop=18, time_stop=11
- `S02_no_extension`: stop=19, time_stop=9
- `S04_qqq_gate`: stop=27, time_stop=14
- `S01_baseline_trend_mom`: stop=32, time_stop=16
- `S03_pullback`: stop=16, time_stop=6
- `S07_pullback_long`: stop=11, time_stop=4

## Data sources

- `AAPL`: yahoo
- `AMZN`: yahoo
- `GOOGL`: yahoo
- `JPM`: yahoo
- `META`: yahoo
- `MSFT`: yahoo
- `NVDA`: yahoo
- `QQQ`: yahoo
- `SPY`: yahoo
- `XOM`: yahoo

## Per-strategy digests

See `strategies/<id>/dashboard.html`, `daily/`, and `closed_trades.csv`.

---
_Generated 2026-12-22T02:52:05.539641+00:00 · paper only_
