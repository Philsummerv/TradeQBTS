"""Performance statistics and overfitting diagnostics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EULER = 0.5772156649


def daily_returns(equity: pd.Series) -> pd.Series:
    """Resample any-bar equity to session-close returns, so Sharpe ratios are
    comparable across 1d / 1h / 5m strategies."""
    idx = equity.index
    days = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    eod = equity.groupby(days).last()
    return eod.pct_change().dropna()


def summarize(equity: pd.Series, trades: pd.DataFrame, position: pd.Series | None = None) -> dict:
    r = daily_returns(equity)
    n_days = len(r)
    total = equity.iloc[-1] / equity.iloc[0] - 1 if len(equity) else 0.0
    years = max(n_days / 252, 1e-9)
    cagr = (1 + total) ** (1 / years) - 1 if total > -1 else -1.0
    vol = r.std() * np.sqrt(252) if n_days > 1 else np.nan
    sharpe = r.mean() / r.std() * np.sqrt(252) if n_days > 1 and r.std() > 0 else 0.0
    downside = r[r < 0].std()
    sortino = r.mean() / downside * np.sqrt(252) if downside and downside > 0 else np.nan
    dd = equity / equity.cummax() - 1
    mdd = dd.min() if len(dd) else 0.0
    out = dict(
        total_return=total, cagr=cagr, ann_vol=vol, sharpe=sharpe, sortino=sortino,
        max_drawdown=mdd, calmar=cagr / abs(mdd) if mdd < 0 else np.nan,
        n_trades=len(trades), days=n_days,
    )
    if len(trades):
        wins = trades.loc[trades.pnl > 0, "pnl"].sum()
        losses = -trades.loc[trades.pnl <= 0, "pnl"].sum()
        out.update(
            win_rate=(trades.pnl > 0).mean(),
            profit_factor=wins / losses if losses > 0 else np.inf,
            avg_trade_ret=trades.ret.mean(),
            median_trade_ret=trades.ret.median(),
            avg_bars_held=trades.bars.mean(),
            trades_per_year=len(trades) / years,
        )
    else:
        out.update(win_rate=np.nan, profit_factor=np.nan, avg_trade_ret=np.nan,
                   median_trade_ret=np.nan, avg_bars_held=np.nan, trades_per_year=0.0)
    if position is not None and len(position):
        out["exposure"] = float((position != 0).mean())
    return out


def deflated_sharpe(daily_rets: pd.Series, n_trials: int, trial_sharpes: np.ndarray | None = None) -> float:
    """Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio.

    Probability that the observed (non-annualized) Sharpe is above the maximum
    Sharpe expected from `n_trials` independent attempts with zero true skill.
    """
    r = np.asarray(daily_rets, float)
    t = len(r)
    if t < 30 or r.std() == 0:
        return np.nan
    sr = r.mean() / r.std(ddof=1)
    if trial_sharpes is not None and len(trial_sharpes) > 1:
        var_sr = np.nanvar(trial_sharpes, ddof=1)
    else:
        var_sr = 1.0 / t  # variance of the SR estimator under the null
    n = max(int(n_trials), 2)
    sr0 = np.sqrt(var_sr) * ((1 - EULER) * stats.norm.ppf(1 - 1 / n) + EULER * stats.norm.ppf(1 - 1 / (n * np.e)))
    skew = stats.skew(r)
    kurt = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(max(1 - skew * sr + (kurt - 1) / 4 * sr**2, 1e-12))
    return float(stats.norm.cdf((sr - sr0) * np.sqrt(t - 1) / denom))


def block_bootstrap_sharpe(daily_rets: pd.Series, n_boot: int = 2000, block: int = 10, seed: int = 0) -> tuple[float, float]:
    """5th/95th percentile of annualized Sharpe under a circular block bootstrap."""
    r = np.asarray(daily_rets, float)
    t = len(r)
    if t < 2 * block:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(t / block))
    out = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, t, nb)
        sample = np.concatenate([np.take(r, np.arange(s, s + block), mode="wrap") for s in starts])[:t]
        sd = sample.std()
        out[b] = sample.mean() / sd * np.sqrt(252) if sd > 0 else 0.0
    return tuple(np.percentile(out, [5, 95]))
