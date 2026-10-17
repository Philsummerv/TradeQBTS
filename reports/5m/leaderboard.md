# Walk-forward leaderboard - QBTS 5m

Data: 2026-07-24 09:30:00-04:00 -> 2026-10-16 15:55:00-04:00 (4680 bars). OOS window starts 2026-09-04 09:30:00-04:00.
Costs: 10 bps slippage per side; stress column = 2x. Earnings: flat the session before each report unless noted.

| strategy          |   oos_sharpe | sharpe_ci90     | dsr   | oos_cagr   | oos_maxdd   |   oos_trades | win_rate   |   profit_factor | avg_trade   |   oos_sharpe_stress |   grid_median_is_sharpe |   param_stability |
|:------------------|-------------:|:----------------|:------|:-----------|:------------|-------------:|:-----------|----------------:|:------------|--------------------:|------------------------:|------------------:|
| orb               |         2.8  | [-0.86, 5.46]   |       | 87.6%      | -4.6%       |           11 | 54.5%      |            2.02 | 0.7%        |                2.02 |                   -1.48 |              0.33 |
| buy_hold          |        -4.26 | [-8.27, -0.90]  |       | -95.4%     | -38.1%      |            3 | 33.3%      |            0.06 | -10.6%      |               -4.29 |                   -1.07 |              1    |
| intraday_momentum |        -6.47 | [-10.70, -4.08] |       | -66.2%     | -13.8%      |           20 | 30.0%      |            0.17 | -0.6%       |               -8.32 |                   -0.47 |              0.33 |
| vwap_revert       |        -6.57 | [-9.06, -4.10]  |       | -90.0%     | -25.1%      |           49 | 38.8%      |            0.35 | -0.5%       |               -8.16 |                   -3.17 |              0.33 |

- **oos_*** metrics are stitched out-of-sample walk-forward results (params picked on the prior window only).
- **dsr**: Deflated Sharpe - probability the OOS Sharpe beats the best of N skill-less strategies. >0.95 is the bar.
- **grid_median_is_sharpe**: median in-sample Sharpe across the whole grid; a family that only works for one combo is fragile.
- **param_stability**: share of folds that picked the most common params.
