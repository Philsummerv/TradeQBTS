# Walk-forward leaderboard - QBTS 1h

Data: 2023-11-17 09:30:00-05:00 -> 2026-10-16 15:30:00-04:00 (5072 bars). OOS window starts 2024-08-21 09:30:00-04:00.
Costs: 10 bps slippage per side; stress column = 2x. Earnings: flat the session before each report unless noted.

| strategy        |   oos_sharpe | sharpe_ci90    |   dsr | oos_cagr   | oos_maxdd   |   oos_trades | win_rate   |   profit_factor | avg_trade   |   oos_sharpe_stress |   grid_median_is_sharpe |   param_stability |
|:----------------|-------------:|:---------------|------:|:-----------|:------------|-------------:|:-----------|----------------:|:------------|--------------------:|------------------------:|------------------:|
| breakout_plus   |         1.65 | [0.68, 2.53]   |  0.55 | 118.4%     | -35.0%      |           44 | 56.8%      |            2.56 | 5.2%        |                1.59 |                    1.07 |              0.31 |
| buy_hold        |         1.57 | [0.37, 2.63]   |  0.49 | 268.6%     | -76.9%      |           13 | 61.5%      |            9.47 | 62.6%       |                1.56 |                    1.31 |              1    |
| ema_trend       |         1.22 | [-0.08, 2.34]  |  0.28 | 125.6%     | -68.3%      |           72 | 30.6%      |            2.71 | 4.1%        |                1.15 |                    0.81 |              0.31 |
| gemini_breakout |         1.17 | [0.22, 2.02]   |  0.24 | 73.8%      | -39.4%      |           45 | 53.3%      |            2.01 | 3.5%        |                1.11 |                    0.87 |              0.31 |
| donchian        |         0.97 | [-0.06, 1.92]  |  0.17 | 64.6%      | -57.3%      |           61 | 41.0%      |            1.68 | 2.8%        |                0.92 |                    0.49 |              0.38 |
| orb             |         0.84 | [-0.37, 1.96]  |  0.13 | 30.4%      | -27.2%      |          109 | 56.9%      |            1.48 | 0.6%        |                0.57 |                    0    |              0.54 |
| rsi2            |         0.2  | [-0.62, 1.10]  |  0.02 | 0.9%       | -25.6%      |           96 | 56.2%      |            1.02 | 0.1%        |                0.05 |                    0.45 |              0.46 |
| gemini_mr       |        -0.27 | [-1.37, 1.10]  |  0    | -5.8%      | -18.8%      |           27 | 48.1%      |            0.79 | -0.2%       |               -0.39 |                    0.04 |              0.3  |
| bb_revert       |        -0.29 | [-1.40, 0.58]  |  0    | -28.8%     | -62.3%      |          117 | 50.4%      |            0.82 | -0.4%       |               -0.47 |                   -0.42 |              0.23 |
| peer_residual   |        -0.49 | [-1.54, 0.59]  |  0    | -15.2%     | -46.5%      |           48 | 47.9%      |            0.75 | -0.5%       |               -0.66 |                   -0.59 |              0.31 |
| vwap_revert     |        -1.35 | [-2.31, -0.14] |  0    | -28.9%     | -55.1%      |           78 | 41.0%      |            0.53 | -0.8%       |               -1.69 |                   -0.3  |              0.54 |

- **oos_*** metrics are stitched out-of-sample walk-forward results (params picked on the prior window only).
- **dsr**: Deflated Sharpe - probability the OOS Sharpe beats the best of N skill-less strategies. >0.95 is the bar.
- **grid_median_is_sharpe**: median in-sample Sharpe across the whole grid; a family that only works for one combo is fragile.
- **param_stability**: share of folds that picked the most common params.
