# Paper cloud multi-strategy — `2026-12-18`

**Window:** 2026-04-01 → 2026-12-17 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **9.75%** · Equal-weight names B&H **8.24%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 14.37% | +4.62% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 9.53% | -0.22% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 0.87% | -8.88% | 50.0% | 1.27 | 20 | 20 | no |
| 4 | `S05_topk_no_ext` | `no_extension` | 0.47% | -9.28% | 44.4% | 1.15 | 18 | 18 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.31% | -9.44% | 37.9% | 1.14 | 29 | 29 | no |
| 6 | `S02_no_extension` | `no_extension` | 0.01% | -9.74% | 39.3% | 1.02 | 28 | 28 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -1.11% | -10.86% | 39.0% | 0.80 | 41 | 41 | no |
| 8 | `S03_pullback` | `pullback` | -1.20% | -10.95% | 30.4% | 0.69 | 23 | 23 | no |
| 9 | `S01_baseline_trend_mom` | `trend_mom` | -1.24% | -11.00% | 37.5% | 0.75 | 48 | 48 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -1.90% | -11.65% | 37.5% | 0.48 | 16 | 16 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S05_topk_no_ext`: stop=12, time_stop=6
- `S10_defensive_no_ext`: stop=18, time_stop=11
- `S02_no_extension`: stop=19, time_stop=9
- `S04_qqq_gate`: stop=27, time_stop=14
- `S03_pullback`: stop=17, time_stop=6
- `S01_baseline_trend_mom`: stop=32, time_stop=16
- `S07_pullback_long`: stop=10, time_stop=6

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
_Generated 2026-12-18T00:57:44.911222+00:00 · paper only_
