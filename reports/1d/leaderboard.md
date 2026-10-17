# Walk-forward leaderboard - QBTS 1d

Data: 2022-08-08 00:00:00 -> 2026-10-16 00:00:00 (1053 bars). OOS window starts 2023-08-09 00:00:00.
Costs: 10 bps slippage per side; stress column = 2x. Earnings: flat the session before each report unless noted.

| strategy        |   oos_sharpe | sharpe_ci90   |   dsr | oos_cagr   | oos_maxdd   |   oos_trades | win_rate   |   profit_factor | avg_trade   |   oos_sharpe_stress |   grid_median_is_sharpe |   param_stability |
|:----------------|-------------:|:--------------|------:|:-----------|:------------|-------------:|:-----------|----------------:|:------------|--------------------:|------------------------:|------------------:|
| buy_hold        |         1.04 | [0.17, 1.90]  |  0.64 | 73.5%      | -71.9%      |           13 | 61.5%      |            3.71 | 36.0%       |                1.03 |                    0.68 |              1    |
| peer_residual   |         1.01 | [0.21, 1.74]  |  0.63 | 40.7%      | -32.0%      |           22 | 59.1%      |            3.25 | 6.0%        |                0.98 |                    0.2  |              0.38 |
| rsi2            |         0.89 | [-0.01, 1.71] |  0.53 | 40.7%      | -45.7%      |           45 | 66.7%      |            1.76 | 3.4%        |                1.01 |                    0.57 |              0.31 |
| breakout_plus   |         0.57 | [-0.11, 1.19] |  0.3  | 14.3%      | -18.8%      |            7 | 42.9%      |            3.17 | 7.1%        |                0.56 |                    0.26 |              0.3  |
| ema_trend       |         0.3  | [-0.66, 1.29] |  0.16 | -26.8%     | -91.4%      |           33 | 36.4%      |            2.01 | 5.3%        |                0.29 |                    0.81 |              0.23 |
| donchian        |         0.29 | [-0.61, 1.14] |  0.16 | -4.5%      | -70.0%      |           18 | 44.4%      |            1.32 | 2.2%        |                0.28 |                    0.44 |              0.15 |
| bb_revert       |         0.26 | [-0.49, 1.03] |  0.14 | -16.8%     | -73.7%      |           26 | 50.0%      |            0.82 | -0.7%       |                0.24 |                   -0.48 |              0.15 |
| gemini_mr       |         0    | [0.00, 0.00]  |       | 0.0%       | 0.0%        |            0 |            |                 |             |                0    |                   -0.45 |              0.5  |
| gemini_breakout |        -0.71 | [-1.63, 0.08] |  0    | -28.0%     | -66.3%      |           12 | 16.7%      |            0.38 | -7.2%       |               -0.73 |                    0.21 |              0.18 |

- **oos_*** metrics are stitched out-of-sample walk-forward results (params picked on the prior window only).
- **dsr**: Deflated Sharpe - probability the OOS Sharpe beats the best of N skill-less strategies. >0.95 is the bar.
- **grid_median_is_sharpe**: median in-sample Sharpe across the whole grid; a family that only works for one combo is fragile.
- **param_stability**: share of folds that picked the most common params.
