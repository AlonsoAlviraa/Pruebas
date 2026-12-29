# Paper cloud multi-strategy — `2026-12-29`

**Window:** 2026-04-10 → 2026-12-28 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **8.70%** · Equal-weight names B&H **7.98%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 10.63% | +1.93% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 10.30% | +1.60% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 0.87% | -7.83% | 50.0% | 1.27 | 20 | 20 | no |
| 4 | `S02_no_extension` | `no_extension` | 0.36% | -8.34% | 39.3% | 1.14 | 28 | 28 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.30% | -8.40% | 37.9% | 1.13 | 29 | 29 | no |
| 6 | `S05_topk_no_ext` | `no_extension` | 0.27% | -8.43% | 47.1% | 1.10 | 17 | 17 | no |
| 7 | `S01_baseline_trend_mom` | `trend_mom` | -1.44% | -10.14% | 36.2% | 0.70 | 47 | 47 | no |
| 8 | `S04_qqq_gate` | `qqq_gate` | -1.48% | -10.19% | 38.1% | 0.75 | 42 | 42 | no |
| 9 | `S03_pullback` | `pullback` | -1.53% | -10.23% | 22.7% | 0.58 | 22 | 22 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.37% | -11.07% | 33.3% | 0.30 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S02_no_extension`: stop=18, time_stop=10
- `S10_defensive_no_ext`: stop=18, time_stop=11
- `S05_topk_no_ext`: stop=11, time_stop=6
- `S01_baseline_trend_mom`: stop=31, time_stop=16
- `S04_qqq_gate`: stop=28, time_stop=14
- `S03_pullback`: stop=17, time_stop=5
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
_Generated 2026-12-29T03:57:38.559399+00:00 · paper only_
