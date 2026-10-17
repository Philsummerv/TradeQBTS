"""Multi-day (swing) strategies. Window lengths are in bars, so the same
strategy can run on 1d or 1h data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import features as F
from .base import Strategy, events, frame, register


def _buy_hold(df, **_):
    return frame(df.index, np.ones(len(df)))


register(Strategy(
    "buy_hold", _buy_hold, {}, {}, "swing",
    "Benchmark: always long, held through earnings.",
    engine={"earnings_flat_days": None},
))


def _gemini_mr(df, floor_len=252, floor_band=0.04, z_th=-1.85, pctb_th=0.05, rsi_len=14, rsi_th=32,
               rvol_th=1.3, exit_len=20, stop_buf=0.022, vix_max=22.0, **_):
    """Gemini 'Signal A' with the hard-coded $11.35 floor replaced by the
    trailing `floor_len`-bar low, so it is testable across history."""
    c = df["close"]
    floor = df["low"].rolling(floor_len, min_periods=min(floor_len, 60)).min()
    z, pctb = F.bollinger(c, 20)
    entry = (c <= floor * (1 + floor_band)) & (z <= z_th) & (pctb <= pctb_th) \
        & (F.rsi(c, rsi_len) <= rsi_th) & (F.rvol(df["volume"]) >= rvol_th)
    exit_ = c >= F.sma(c, exit_len)
    vix = df["vix"] if "vix" in df else pd.Series(np.nan, index=df.index)
    size = np.where(vix > vix_max, 0.5, 1.0)
    return frame(df.index, events(entry, exit_), stop=floor * (1 - stop_buf), size=size)


register(Strategy(
    "gemini_mr", _gemini_mr,
    dict(floor_len=252, floor_band=0.04, z_th=-1.85, pctb_th=0.05, rsi_len=14, rsi_th=32, rvol_th=1.3,
         exit_len=20, stop_buf=0.022, vix_max=22.0, max_hold_bars=20),
    dict(floor_band=[0.04, 0.10, 0.20], z_th=[-1.5, -1.85], rsi_th=[32, 40], rvol_th=[1.0, 1.3], exit_len=[10, 20]),
    "swing", "Gemini signal A: oversold bounce near the trailing 52-week low.",
))


def _gemini_breakout(df, sma_len=20, rvol_th=2.2, obv_n=10, avwap_len=252, vix_max=22.0, **_):
    c = df["close"]
    m = F.sma(c, sma_len)
    avwap = F.rolling_low_anchor_vwap(df, avwap_len)
    vix = df["vix"] if "vix" in df else pd.Series(np.nan, index=df.index)
    entry = (c > m) & (c > avwap) & (F.rvol(df["volume"]) >= rvol_th) \
        & (F.rolling_slope(F.obv(df), obv_n) > 0) & ~(vix > vix_max)
    return frame(df.index, events(entry, c < m))


register(Strategy(
    "gemini_breakout", _gemini_breakout,
    dict(sma_len=20, rvol_th=2.2, obv_n=10, avwap_len=252, vix_max=22.0, trail_atr_mult=1.5, take_profit_pct=0.30),
    dict(sma_len=[10, 20], rvol_th=[1.5, 2.2, 3.0], trail_atr_mult=[1.5, 2.5, 3.5], take_profit_pct=[0.15, 0.30, None]),
    "swing", "Gemini signal B: volume-expansion break above SMA / 52w-low AVWAP.",
))


def _rsi2(df, rsi_len=2, entry_th=10, exit_th=70, trend_len=0, **_):
    c = df["close"]
    r = F.rsi(c, rsi_len)
    entry = r <= entry_th
    if trend_len:
        entry &= c > F.sma(c, trend_len)
    return frame(df.index, events(entry, r >= exit_th))


register(Strategy(
    "rsi2", _rsi2,
    dict(rsi_len=2, entry_th=10, exit_th=70, trend_len=0, max_hold_bars=10),
    dict(entry_th=[5, 10, 20], exit_th=[50, 70], trend_len=[0, 50, 100], max_hold_bars=[5, 10]),
    "swing", "Connors-style short-term oversold (RSI-2) bounce, long only.",
))


def _bb_revert(df, n=20, z_entry=2.0, z_exit=0.0, **_):
    z, _ = F.bollinger(df["close"], n)
    return frame(df.index, events(z <= -z_entry, z >= z_exit, z >= z_entry, z <= -z_exit))


register(Strategy(
    "bb_revert", _bb_revert,
    dict(n=20, z_entry=2.0, z_exit=0.0, stop_atr_mult=3.0, allow_short=False),
    dict(n=[10, 20], z_entry=[1.5, 2.0, 2.5], z_exit=[0.0, 0.5], stop_atr_mult=[2.0, 3.0], allow_short=[False, True]),
    "swing", "Bollinger z-score mean reversion to the moving average.",
))


def _donchian(df, entry_n=20, exit_n=10, **_):
    c, h, l = df["close"], df["high"], df["low"]
    up = h.shift(1).rolling(entry_n).max()
    dn = l.shift(1).rolling(entry_n).min()
    xl = l.shift(1).rolling(exit_n).min()
    xs = h.shift(1).rolling(exit_n).max()
    return frame(df.index, events(c > up, c < xl, c < dn, c > xs))


register(Strategy(
    "donchian", _donchian,
    dict(entry_n=20, exit_n=10, trail_atr_mult=None, allow_short=False),
    dict(entry_n=[10, 20, 55], exit_n=[5, 10, 20], trail_atr_mult=[None, 2.0, 3.0], allow_short=[False, True]),
    "swing", "Channel breakout trend following (turtle-style).",
))


def _ema_trend(df, fast=10, slow=50, **_):
    f, s = F.ema(df["close"], fast), F.ema(df["close"], slow)
    return frame(df.index, events(f > s, f < s, f < s, f > s))


register(Strategy(
    "ema_trend", _ema_trend,
    dict(fast=10, slow=50, stop_atr_mult=None, allow_short=False),
    dict(fast=[5, 10, 20], slow=[30, 50, 100], stop_atr_mult=[None, 3.0], allow_short=[False, True]),
    "swing", "EMA crossover trend following.",
))


def _peer_residual(df, k=5, th=2.0, beta_n=60, **_):
    """QBTS tends to trade as a basket with IONQ/RGTI. Fade large
    idiosyncratic divergences from the peer basket."""
    res = F.peer_residual(df, beta_n=beta_n)
    z = res.rolling(k).sum() / (res.rolling(60).std() * np.sqrt(k))
    return frame(df.index, events(z <= -th, z >= 0, z >= th, z <= 0))


register(Strategy(
    "peer_residual", _peer_residual,
    dict(k=5, th=2.0, beta_n=60, max_hold_bars=10, allow_short=False),
    dict(k=[3, 5, 10], th=[1.5, 2.0, 2.5], allow_short=[False, True], max_hold_bars=[5, 10]),
    "swing", "Mean reversion of QBTS residual return vs IONQ/RGTI basket.",
))


def _breakout_plus(df, sma_len=20, rvol_th=2.2, obv_n=10, avwap_len=252, vix_max=22.0,
                   regime="none", regime_len=100, peer_confirm=False, vol_target=None, vol_len=20, **_):
    """gemini_breakout plus the filters most likely to help a news-driven
    momentum name:
      regime       'none' | 'self' (QBTS above its regime_len SMA)
                   | 'peers' (IONQ+RGTI basket above its SMA) | 'qqq' (QQQ above its SMA)
      peer_confirm basket also up over the last 5 bars (sector move, not a one-off)
      vol_target   annualised vol target -> size = min(1, target / realised vol)
    """
    base = _gemini_breakout(df, sma_len=sma_len, rvol_th=rvol_th, obv_n=obv_n, avwap_len=avwap_len, vix_max=vix_max)
    t = base["target"].to_numpy(copy=True)
    ok = pd.Series(True, index=df.index)
    basket_cols = [c for c in ("ionq_close", "rgti_close") if c in df]
    basket = df[basket_cols].div(df[basket_cols].iloc[0]).mean(axis=1) if basket_cols else None
    if regime == "self":
        ok &= df["close"] > F.sma(df["close"], regime_len)
    elif regime == "peers" and basket is not None:
        ok &= basket > F.sma(basket, regime_len)
    elif regime == "qqq" and "qqq_close" in df:
        ok &= df["qqq_close"] > F.sma(df["qqq_close"], regime_len)
    if peer_confirm and basket is not None:
        ok &= basket > basket.shift(5)
    t[(t == 1) & ~ok.to_numpy(bool)] = np.nan  # filters gate entries only; exits unchanged
    size = None
    if vol_target:
        from ..engine import infer_bars_per_year
        rv = F.log_ret(df["close"]).rolling(vol_len).std() * np.sqrt(infer_bars_per_year(df.index))
        size = np.clip(vol_target / rv, 0.1, 1.0).fillna(0.5).to_numpy()
    return frame(df.index, t, size=size)


register(Strategy(
    "breakout_plus", _breakout_plus,
    dict(sma_len=20, rvol_th=2.2, obv_n=10, avwap_len=252, vix_max=22.0, trail_atr_mult=2.5, take_profit_pct=0.30,
         regime="none", regime_len=100, peer_confirm=False, vol_target=None),
    dict(sma_len=[10, 20], rvol_th=[2.2, 3.0], trail_atr_mult=[2.5, 3.5],
         regime=["none", "self", "peers", "qqq"], peer_confirm=[False, True], vol_target=[None, 0.8]),
    "swing", "gemini_breakout + regime filter, peer confirmation and vol-target sizing.",
))



def _prior_session(df, daily: pd.Series) -> np.ndarray:
    """Map a per-session series onto bars using the PREVIOUS session's value."""
    day = (df.index.tz_localize(None) if df.index.tz is not None else df.index).normalize()
    return daily.shift(1).reindex(day).to_numpy()


def _short_offering(df, hold_days=10, regime="none", regime_len=50, max_run=0.20, stop_pct=0.25, size=0.5, **_):
    """Short QBTS at the first open after an SEC offering/shelf filing becomes
    public; cover after `hold_days` sessions, or at the stop.

    The entry is decided before that open, so it only uses `dilution_at_open`
    and previous-session closes. All lookbacks are in sessions and the stop is
    a percentage, so 1d and 1h behave alike:
      regime 'none'       every filing
             'below_sma'  previous close below its regime_len-session SMA
             'no_run'     previous 5-session return below max_run (skip squeeze setups)
      stop_pct            buy-stop this far above the previous session close
      size                fraction of equity shorted (squeezes are violent)
    """
    n = len(df)
    if "dilution_at_open" not in df:
        return frame(df.index, np.full(n, np.nan))
    day = (df.index.tz_localize(None) if df.index.tz is not None else df.index).normalize()
    dc = df["close"].groupby(day).last()
    c1 = _prior_session(df, dc)
    ok = df["dilution_at_open"].fillna(False).to_numpy(bool, copy=True)
    if regime == "below_sma":
        ok &= c1 < _prior_session(df, dc.rolling(regime_len).mean())
    elif regime == "no_run":
        ok &= _prior_session(df, dc / dc.shift(5) - 1) < max_run
    stop = c1 * (1 + stop_pct) if stop_pct else None
    out = frame(df.index, np.where(df["days_since_dilution"] >= hold_days, 0.0, np.nan), stop=stop,
                size=np.full(n, size))
    out["open_target"] = np.where(ok, -1.0, np.nan)
    return out


register(Strategy(
    "short_offering", _short_offering,
    dict(hold_days=10, regime="none", regime_len=50, max_run=0.20, stop_pct=0.25, size=0.5, allow_short=True),
    dict(hold_days=[3, 10, 20], regime=["none", "below_sma", "no_run"], stop_pct=[0.15, 0.25]),
    "swing", "Short the open after an SEC offering/shelf filing; cover after N sessions.",
    wf=dict(min_trades=2),
))
