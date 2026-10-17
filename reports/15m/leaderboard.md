# Walk-forward leaderboard - QBTS 15m

Data: 2026-07-24 09:30:00-04:00 -> 2026-10-16 15:45:00-04:00 (1560 bars). OOS window starts 2026-09-04 09:30:00-04:00.
Costs: 10 bps slippage per side; stress column = 2x. Earnings: flat the session before each report unless noted.

| strategy          |   oos_sharpe | sharpe_ci90     | dsr   | oos_cagr   | oos_maxdd   |   oos_trades | win_rate   |   profit_factor | avg_trade   |   oos_sharpe_stress |   grid_median_is_sharpe |   param_stability |
|:------------------|-------------:|:----------------|:------|:-----------|:------------|-------------:|:-----------|----------------:|:------------|--------------------:|------------------------:|------------------:|
| orb               |         1.11 | [-3.23, 4.14]   |       | 22.9%      | -4.3%       |           10 | 60.0%      |            1.34 | 0.3%        |                0.08 |                   -1.5  |              0.67 |
| buy_hold          |        -4.47 | [-9.10, -0.85]  |       | -95.5%     | -39.0%      |            3 | 33.3%      |            0.09 | -10.6%      |               -4.5  |                   -1.07 |              1    |
| vwap_revert       |        -5.58 | [-8.35, -1.90]  |       | -85.5%     | -22.4%      |           26 | 38.5%      |            0.26 | -0.8%       |               -6.13 |                   -2.29 |              0.33 |
| intraday_momentum |        -6.47 | [-10.70, -4.08] |       | -66.2%     | -13.8%      |           20 | 30.0%      |            0.17 | -0.6%       |               -8.32 |                   -0.47 |              0.33 |

- **oos_*** metrics are stitched out-of-sample walk-forward results (params picked on the prior window only).
- **dsr**: Deflated Sharpe - probability the OOS Sharpe beats the best of N skill-less strategies. >0.95 is the bar.
- **grid_median_is_sharpe**: median in-sample Sharpe across the whole grid; a family that only works for one combo is fragile.
- **param_stability**: share of folds that picked the most common params.
