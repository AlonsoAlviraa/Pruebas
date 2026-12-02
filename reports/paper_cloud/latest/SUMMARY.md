# Paper cloud multi-strategy — `2026-12-02`

**Window:** 2026-03-17 → 2026-12-02 · **Capital:** VIRTUAL $100,000 · **mode:** paper

**Data:** REAL free market (10/10 tickers) — `yahoo`

**Benchmarks:** SPY B&H **10.21%** · Equal-weight names B&H **9.69%**

Free cloud batch (GitHub Actions). Not financial advice.

## Ranking by total return

| Rank | Strategy | Mode | Return | vs SPY | WR | PF | Closed | Entries | Kill |
|------|----------|------|--------|--------|----|----|--------|---------|------|
| 1 | `S09_qqq_bh_proxy` | `qqq_hold` | 10.15% | -0.05% | n/a | n/a | 0 | 1 | no |
| 2 | `S08_qqq_hold_regime` | `qqq_hold` | 8.73% | -1.48% | n/a | n/a | 0 | 1 | no |
| 3 | `S06_combined_v1` | `combined_v1` | 1.65% | -8.56% | 50.0% | 1.55 | 20 | 20 | no |
| 4 | `S05_topk_no_ext` | `no_extension` | 0.87% | -9.34% | 50.0% | 1.32 | 18 | 18 | no |
| 5 | `S10_defensive_no_ext` | `no_extension` | 0.48% | -9.72% | 39.3% | 1.22 | 28 | 28 | no |
| 6 | `S02_no_extension` | `no_extension` | 0.25% | -9.95% | 40.7% | 1.10 | 27 | 27 | no |
| 7 | `S04_qqq_gate` | `qqq_gate` | -0.71% | -10.91% | 40.0% | 0.87 | 40 | 40 | no |
| 8 | `S01_baseline_trend_mom` | `trend_mom` | -1.05% | -11.26% | 37.8% | 0.77 | 45 | 45 | no |
| 9 | `S03_pullback` | `pullback` | -1.55% | -11.76% | 27.3% | 0.59 | 22 | 22 | no |
| 10 | `S07_pullback_long` | `combined_v2` | -2.29% | -12.49% | 33.3% | 0.38 | 15 | 15 | no |

## Exit reasons (per strategy)

- `S06_combined_v1`: stop=13, time_stop=7
- `S05_topk_no_ext`: stop=13, time_stop=5
- `S10_defensive_no_ext`: stop=17, time_stop=11
- `S02_no_extension`: stop=18, time_stop=9
- `S04_qqq_gate`: stop=26, time_stop=14
- `S01_baseline_trend_mom`: stop=29, time_stop=16
- `S03_pullback`: stop=16, time_stop=6
- `S07_pullback_long`: stop=10, time_stop=5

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
_Generated 2026-12-02T16:59:51.772529+00:00 · paper only_
