# Paper cloud multi-strategy — `2026-12-31`

**Window:** 2026-04-13 → 2026-12-29 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **7.31%** · Equal-weight names B&H **6.52%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 10.38% | +3.07% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 10.05% | +2.74% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 1.65% | -5.66% | 50.0% | 1.55 | 20 | 20 | no |
| 4 | `S05_topk_no_ext` | `no_extension` | 0.87% | -6.44% | 50.0% | 1.32 | 18 | 18 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.48% | -6.83% | 39.3% | 1.22 | 28 | 28 | no |
| 6 | `S02_no_extension` | `no_extension` | 0.10% | -7.21% | 39.3% | 1.05 | 28 | 28 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -0.70% | -8.02% | 40.0% | 0.87 | 40 | 40 | no |
| 8 | `S01_baseline_trend_mom` | `trend_mom` | -1.17% | -8.48% | 37.0% | 0.75 | 46 | 46 | no |
| 9 | `S03_pullback` | `pullback` | -1.59% | -8.90% | 22.7% | 0.57 | 22 | 22 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.56% | -9.87% | 33.3% | 0.28 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S05_topk_no_ext`: stop=13, time_stop=5
- `S10_defensive_no_ext`: stop=17, time_stop=11
- `S02_no_extension`: stop=19, time_stop=9
- `S04_qqq_gate`: stop=26, time_stop=14
- `S01_baseline_trend_mom`: stop=30, time_stop=16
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
_Generated 2026-12-31T01:53:33.426498+00:00 · paper only_
