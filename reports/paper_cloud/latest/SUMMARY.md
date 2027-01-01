# Paper cloud multi-strategy — `2027-01-01`

**Window:** 2026-04-14 → 2026-12-30 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **5.06%** · Equal-weight names B&H **3.65%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 7.75% | +2.69% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 7.50% | +2.44% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 1.27% | -3.79% | 50.0% | 1.41 | 20 | 20 | no |
| 4 | `S05_topk_no_ext` | `no_extension` | 0.55% | -4.51% | 50.0% | 1.20 | 18 | 18 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.25% | -4.81% | 35.7% | 1.12 | 28 | 28 | no |
| 6 | `S02_no_extension` | `no_extension` | -0.16% | -5.22% | 39.3% | 0.97 | 28 | 28 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -1.46% | -6.52% | 39.0% | 0.73 | 41 | 41 | no |
| 8 | `S03_pullback` | `pullback` | -1.66% | -6.72% | 22.7% | 0.56 | 22 | 22 | no |
| 9 | `S01_baseline_trend_mom` | `trend_mom` | -1.75% | -6.81% | 36.2% | 0.63 | 47 | 47 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.53% | -7.59% | 33.3% | 0.28 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=14, time_stop=6
- `S05_topk_no_ext`: stop=14, time_stop=4
- `S10_defensive_no_ext`: stop=17, time_stop=11
- `S02_no_extension`: stop=19, time_stop=9
- `S04_qqq_gate`: stop=28, time_stop=13
- `S03_pullback`: stop=17, time_stop=5
- `S01_baseline_trend_mom`: stop=32, time_stop=15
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
_Generated 2027-01-01T02:03:27.112507+00:00 · paper only_
