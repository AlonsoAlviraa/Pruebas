# Paper cloud multi-strategy — `2026-12-15`

**Window:** 2026-03-30 → 2026-12-15 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **9.98%** · Equal-weight names B&H **8.68%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 11.06% | +1.08% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 3.07% | -6.90% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 0.87% | -9.11% | 50.0% | 1.27 | 20 | 20 | no |
| 4 | `S10_defensive_no_ext` | `no_extension` | 0.30% | -9.68% | 37.9% | 1.13 | 29 | 29 | no |
| 5 | `S05_topk_no_ext` | `no_extension` | 0.27% | -9.71% | 47.1% | 1.10 | 17 | 17 | no |
| 6 | `S02_no_extension` | `no_extension` | 0.20% | -9.78% | 39.3% | 1.08 | 28 | 28 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -1.11% | -11.08% | 39.0% | 0.80 | 41 | 41 | no |
| 8 | `S03_pullback` | `pullback` | -1.20% | -11.18% | 30.4% | 0.69 | 23 | 23 | no |
| 9 | `S01_baseline_trend_mom` | `trend_mom` | -1.32% | -11.30% | 37.0% | 0.72 | 46 | 46 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -1.90% | -11.88% | 37.5% | 0.48 | 16 | 16 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S10_defensive_no_ext`: stop=18, time_stop=11
- `S05_topk_no_ext`: stop=11, time_stop=6
- `S02_no_extension`: stop=18, time_stop=10
- `S04_qqq_gate`: stop=27, time_stop=14
- `S03_pullback`: stop=17, time_stop=6
- `S01_baseline_trend_mom`: stop=30, time_stop=16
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
_Generated 2026-12-15T15:38:48.475884+00:00 · paper only_
