# KalmanPairs -- Backtest Report

> **Out-of-sample only.** The model is fitted on the training set (80%).
> All trades occur strictly in the test set (20%).

## Strategy Configuration

| Parameter | Value |
|-----------|-------|
| Entry z-score | ±2.0 |
| Exit z-score  | ±0.5 |
| Hedge ratio   | Kalman filter (dynamic) |
| Regime filter | 2-state HMM (mean-reverting only) |
| Slippage      | $0.001 / share |

## Performance: Regime-Filtered Strategy

| Metric | Value |
|--------|-------|
| N Trades | 5 |
| Win Rate | 40.0% |
| Total PnL | $3.28 |
| Avg PnL/Trade | $0.66 |
| Sharpe (ann) | 0.308 |
| Max Drawdown | $-4.97 |
| Avg Hold | 17.8 days |
| Profit Factor | 1.472 |

## Performance: Unfiltered Baseline

| Metric | Value |
|--------|-------|
| N Trades | 5 |
| Win Rate | 40.0% |
| Total PnL | $3.28 |
| Sharpe (ann) | 0.308 |
| Max Drawdown | $-4.97 |

## Regime Filter Value-Add

The HMM regime filter improved total PnL by **$0.00**.

## Trade Log

| Entry Date          | Exit Date           | Direction   |   Entry Z |   Exit Z |   Beta |   GLD Entry |   GLD Exit |   PnL ($) |   Hold (days) |
|:--------------------|:--------------------|:------------|----------:|---------:|-------:|------------:|-----------:|----------:|--------------:|
| 2023-12-04 00:00:00 | 2023-12-18 00:00:00 | Long        |    -2.316 |   -0.422 | 1.7102 |      138.39 |     137.16 |   -1.7666 |            14 |
| 2024-03-25 00:00:00 | 2024-04-03 00:00:00 | Long        |    -2.592 |    0.082 | 1.6229 |      147.61 |     152.74 |    4.3126 |             9 |
| 2024-08-01 00:00:00 | 2024-08-20 00:00:00 | Short       |     2.348 |    0.466 | 1.495  |      181.16 |     187.66 |   -4.9746 |            19 |
| 2024-11-20 00:00:00 | 2024-12-25 00:00:00 | Long        |    -2.783 |   -0.108 | 1.5037 |      211.36 |     223.77 |    5.9043 |            35 |
| 2025-02-05 00:00:00 | 2025-02-17 00:00:00 | Short       |     2.435 |   -0.16  | 1.4602 |      220.94 |     223.24 |   -0.1978 |            12 |

## Known Limitations

- **Capacity:** This strategy is designed for ETF-level liquidity; it would not scale to institutional size.
- **Regime labelling:** The HMM regime labelling heuristic (low variance = mean-reverting) can mis-classify during volatility regime shifts.
- **No transaction cost modelling beyond slippage:** Market impact, borrow costs, and financing are not modelled.
- **Single pair:** Results may not generalise to other pairs or asset classes.