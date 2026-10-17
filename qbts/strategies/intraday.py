"""Day-trading strategies: always flat at the session close (eod_flat)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import features as F
from .base import Strategy, events, frame, register

INTRA = ("5m", "15m", "1h")


def _minutes_from_open(idx: pd.DatetimeIndex) -> np.ndarray:
    return np.asarray((idx.hour - 9) * 60 + idx.minute - 30)


def _orb(df, or_minutes=30, cutoff_minutes=180, stop_mode="low", tp_r=2.0, rvol_th=0.0, **_):
    """Opening-range breakout: first close outside the first `or_minutes`
    range, entries only until `cutoff_minutes` after the open."""
    idx = df.index
    g = F.session_dates(idx)
    mins = _minutes_from_open(idx)
    bar_len = int(np.median(np.diff(mins)[np.diff(mins) > 0])) if len(df) > 1 else 5
    in_or = mins + bar_len <= or_minutes
    hi = df["high"].where(in_or).groupby(g).transform("max")
    lo = df["low"].where(in_or).groupby(g).transform("min")
    c = df["close"]
    window = ~in_or & (mins < cutoff_minutes)
    rv = F.rvol_time_of_day(df["volume"]) if rvol_th else pd.Series(np.inf, index=idx)
    long_raw = window & (c > hi) & (rv >= rvol_th)
    short_raw = window & (c < lo) & (rv >= rvol_th)
    # first breakout of the day only
    first_any = (long_raw | short_raw).astype(int).groupby(g).cumsum() == 1
    le, se = long_raw & first_any, short_raw & first_any
    rng = hi - lo
    mid = (hi + lo) / 2
    stop = np.where(le, lo if stop_mode == "low" else mid, np.where(se, hi if stop_mode == "low" else mid, np.nan))
    tp = np.where(le, c + tp_r * rng, np.where(se, c - tp_r * rng, np.nan)) if tp_r else None
    return frame(idx, events(le, None, se, None), stop=stop, tp=tp)


register(Strategy(
    "orb", _orb,
    dict(or_minutes=30, cutoff_minutes=180, stop_mode="low", tp_r=2.0, rvol_th=0.0, allow_short=True),
    dict(or_minutes=[15, 30, 60], stop_mode=["low", "mid"], tp_r=[1.0, 2.0, None], allow_short=[False, True]),
    "intraday", "Opening-range breakout, one trade per day, flat at the close.",
    intervals=INTRA, engine={"eod_flat": True},
))


def _vwap_revert(df, k=2.0, skip_minutes=30, **_):
    idx = df.index
    vw = F.session_vwap(df)
    a = F.atr(df, 14)
    d = (df["close"] - vw) / a
    ok = pd.Series(_minutes_from_open(idx) >= skip_minutes, index=idx)
    return frame(idx, events(ok & (d <= -k), d >= 0, ok & (d >= k), d <= 0))


register(Strategy(
    "vwap_revert", _vwap_revert,
    dict(k=2.0, skip_minutes=30, stop_atr_mult=2.0, allow_short=False),
    dict(k=[1.0, 1.5, 2.0, 3.0], stop_atr_mult=[1.5, 3.0], allow_short=[False, True], skip_minutes=[15, 60]),
    "intraday", "Fade stretches from the session VWAP (in ATR units).",
    intervals=INTRA, engine={"eod_flat": True},
))


def _intraday_momentum(df, signal_minutes=30, entry_minutes=330, th=0.0, **_):
    """Gao-Han-Li-Zhou intraday momentum: the return from the prior close to
    `signal_minutes` after the open predicts the last part of the session.
    Enter at `entry_minutes` after the open, exit at the close."""
    idx = df.index
    g = F.session_dates(idx)
    mins = _minutes_from_open(idx)
    bar_len = int(np.median(np.diff(mins)[np.diff(mins) > 0])) if len(df) > 1 else 5
    c = df["close"]
    sess_close = c.groupby(g).last()
    prev_close = pd.Series(pd.DatetimeIndex(g), index=idx).map(sess_close.shift(1))
    sig_px = c.where(mins + bar_len == signal_minutes).groupby(g).transform("max")
    r = sig_px / prev_close - 1
    at = pd.Series(mins + bar_len == entry_minutes, index=idx)  # decide at close of bar ending at entry time
    return frame(idx, events(at & (r > th), None, at & (r < -th), None))


register(Strategy(
    "intraday_momentum", _intraday_momentum,
    dict(signal_minutes=30, entry_minutes=330, th=0.0, allow_short=True),
    dict(signal_minutes=[30, 60], entry_minutes=[300, 330, 360], th=[0.0, 0.01, 0.02], allow_short=[False, True]),
    "intraday", "First-half-hour return predicts the final part of the session.",
    intervals=("5m", "15m"), engine={"eod_flat": True},
))
