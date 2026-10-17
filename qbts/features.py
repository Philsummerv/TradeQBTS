"""Causal technical features. Every value at bar t uses data up to and
including bar t only (tests/test_features.py enforces this)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def wilder(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder(d.clip(lower=0), n)
    dn = wilder(-d.clip(upper=0), n)
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).where(dn != 0, 100.0)


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift()
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    return wilder(true_range(df), n)


def bollinger(close: pd.Series, n: int = 20, k: float = 2.0):
    m = sma(close, n)
    sd = close.rolling(n, min_periods=n).std()
    z = (close - m) / sd
    pct_b = (close - (m - k * sd)) / (2 * k * sd)
    return z, pct_b


def rvol(volume: pd.Series, n: int = 20) -> pd.Series:
    """Volume relative to the mean of the *previous* n bars."""
    return volume / volume.shift(1).rolling(n, min_periods=n).mean()


def rvol_time_of_day(volume: pd.Series, n_days: int = 20) -> pd.Series:
    """Intraday RVOL: compare with the same bar-of-day over the previous n
    sessions (raw intraday volume is U-shaped, so plain RVOL is misleading)."""
    idx = volume.index
    slot = idx.hour * 60 + idx.minute
    out = pd.Series(np.nan, index=idx)
    for s in np.unique(slot):
        m = slot == s
        v = volume[m]
        out[m] = (v / v.shift(1).rolling(n_days, min_periods=max(5, n_days // 2)).mean()).values
    return out


def obv(df: pd.DataFrame) -> pd.Series:
    return (np.sign(df["close"].diff()).fillna(0) * df["volume"]).cumsum()


def rolling_slope(s: pd.Series, n: int = 10) -> pd.Series:
    x = np.arange(n) - (n - 1) / 2
    denom = (x**2).sum()
    return s.rolling(n, min_periods=n).apply(lambda w: (x * (w - w.mean())).sum() / denom, raw=True)


def rolling_low_anchor_vwap(df: pd.DataFrame, n: int = 252) -> pd.Series:
    """VWAP anchored at the lowest low of the trailing n bars (causal: the
    anchor at bar t is chosen among bars <= t)."""
    tp = (df["high"] + df["low"] + df["close"]) / 3
    pv = np.concatenate([[0.0], np.cumsum((tp * df["volume"]).values)])
    vv = np.concatenate([[0.0], np.cumsum(df["volume"].values)])
    lows = df["low"].values
    out = np.full(len(df), np.nan)
    for t in range(len(df)):
        a0 = max(0, t - n + 1)
        a = a0 + int(np.argmin(lows[a0 : t + 1]))
        v = vv[t + 1] - vv[a]
        if v > 0:
            out[t] = (pv[t + 1] - pv[a]) / v
    return pd.Series(out, index=df.index)


def session_dates(idx: pd.DatetimeIndex) -> np.ndarray:
    return (idx.tz_localize(None) if idx.tz is not None else idx).normalize().values


def session_vwap(df: pd.DataFrame) -> pd.Series:
    tp = (df["high"] + df["low"] + df["close"]) / 3
    g = session_dates(df.index)
    pv = (tp * df["volume"]).groupby(g).cumsum()
    v = df["volume"].groupby(g).cumsum()
    return pv / v.replace(0, np.nan)


def bar_of_session(idx: pd.DatetimeIndex) -> pd.Series:
    g = session_dates(idx)
    return pd.Series(1, index=idx).groupby(g).cumsum() - 1


def is_last_bar_of_session(idx: pd.DatetimeIndex) -> np.ndarray:
    g = session_dates(idx)
    last = np.ones(len(idx), dtype=bool)
    last[:-1] = g[1:] != g[:-1]
    return last


def log_ret(s: pd.Series, n: int = 1) -> pd.Series:
    return np.log(s / s.shift(n))


def peer_residual(df: pd.DataFrame, peers=("ionq_close", "rgti_close"), beta_n: int = 60, ret_n: int = 1) -> pd.Series:
    """QBTS return minus rolling-beta * equal-weight peer basket return."""
    cols = [c for c in peers if c in df.columns]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    r = log_ret(df["close"], ret_n)
    rb = pd.concat([log_ret(df[c], ret_n) for c in cols], axis=1).mean(axis=1)
    r1 = log_ret(df["close"])
    rb1 = pd.concat([log_ret(df[c]) for c in cols], axis=1).mean(axis=1)
    beta = r1.rolling(beta_n).cov(rb1) / rb1.rolling(beta_n).var()
    return r - beta * rb
