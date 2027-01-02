# Paper cloud multi-strategy — `2027-01-02`

**Window:** 2026-04-15 → 2026-12-31 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **3.35%** · Equal-weight names B&H **1.78%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 5.12% | +1.77% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 4.99% | +1.64% | n/a | n/a | 0 | 1 | no |
| 3 | `S05_topk_no_ext` | `no_extension` | -0.01% | -3.36% | 44.4% | 1.01 | 18 | 18 | no |
| 4 | `S06_combined_v1` | `combined_v1` | -0.80% | -4.15% | 40.0% | 0.81 | 20 | 20 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | -1.13% | -4.49% | 28.6% | 0.62 | 28 | 28 | no |
| 6 | `S02_no_extension` | `no_extension` | -1.29% | -4.65% | 34.6% | 0.62 | 26 | 26 | no |
| 7 | `S03_pullback` | `pullback` | -1.66% | -5.01% | 22.7% | 0.56 | 22 | 22 | no |
| 8 | `S04_qqq_gate` | `qqq_gate` | -1.74% | -5.09% | 39.0% | 0.66 | 41 | 41 | no |
| 9 | `S01_baseline_trend_mom` | `trend_mom` | -1.99% | -5.34% | 36.2% | 0.57 | 47 | 47 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.53% | -5.88% | 33.3% | 0.28 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S05_topk_no_ext`: stop=13, time_stop=5
- `S06_combined_v1`: stop=14, time_stop=6
- `S10_defensive_no_ext`: stop=18, time_stop=10
- `S02_no_extension`: stop=18, time_stop=8
- `S03_pullback`: stop=17, time_stop=5
- `S04_qqq_gate`: stop=28, time_stop=13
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
_Generated 2027-01-02T02:11:30.958149+00:00 · paper only_
