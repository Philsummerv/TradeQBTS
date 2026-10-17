"""Bar-by-bar backtest engine for a single instrument.

Timing model (no lookahead):
  * A strategy decides at the CLOSE of bar t (it may use bar t's data).
  * Signal-driven orders fill at the OPEN of bar t+1, plus slippage.
  * Protective stops / take-profits are checked against bar t+1..n highs and
    lows. A gap through the level fills at the open (worse), not the level.
    If stop and target are both touched inside one bar, the stop wins.
  * Calendar-driven exits (end-of-day flat, earnings blackout, max hold) fill
    at the close of the bar on which they trigger, since they are known in
    advance and can be sent as market-on-close orders.
  * Dilution (SEC offering/shelf filings): no new longs for
    `dilution_lockout_days` sessions after a filing's reaction day; with
    `dilution_exit` an open long is sold at the first open after the filing
    became public (filings land after the close, so this is the gap open).

Strategy output (DataFrame aligned to the data index):
  target : 1 long, -1 short, 0 flat, NaN = keep current state
  stop   : optional absolute stop price for a NEW entry
  tp     : optional absolute take-profit price for a NEW entry
  size   : optional 0..1 multiplier on the allocation
  open_target : optional target executed at THIS bar's open (before `target`
           from the prior close is overridden). It may only use information
           public before the open: prior closes and `dilution_at_open`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace

import numpy as np
import pandas as pd

from .features import atr as atr_fn, is_last_bar_of_session


@dataclass
class EngineConfig:
    initial_cash: float = 100_000.0
    slippage_bps: float = 10.0          # per side, applied to every fill
    commission_per_share: float = 0.0
    alloc: float = 1.0                  # max fraction of equity in the position
    risk_per_trade: float | None = None # e.g. 0.01 -> size so stop-out loses 1% equity
    allow_short: bool = False
    borrow_rate_annual: float = 0.15    # quantum small caps are often hard-to-borrow
    eod_flat: bool = False              # intraday strategies: flat at each session close
    max_hold_bars: int | None = None
    stop_atr_mult: float | None = None  # default stop if strategy gives none
    trail_atr_mult: float | None = None # ratchet stop at close by k * ATR
    take_profit_pct: float | None = None
    atr_len: int = 14
    earnings_flat_days: int | None = 1  # flatten at close when 1 <= days_to_earnings <= this
    dilution_lockout_days: int | None = None  # block new longs while days_since_dilution < this
    dilution_exit: bool = False         # sell longs at the first open after a dilution filing
    integer_shares: bool = True
    bars_per_year: float | None = None  # inferred if None

    @classmethod
    def field_names(cls):
        return {f.name for f in fields(cls)}

    def with_params(self, params: dict) -> "EngineConfig":
        names = self.field_names()
        return replace(self, **{k: v for k, v in params.items() if k in names})


@dataclass
class Result:
    equity: pd.Series
    position: pd.Series
    trades: pd.DataFrame
    config: EngineConfig
    final_state: dict
    stop_level: pd.Series | None = None  # working stop per bar (NaN when flat/no stop)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().fillna(0.0)


def infer_bars_per_year(idx: pd.DatetimeIndex) -> float:
    days = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    per_day = pd.Series(1, index=days).groupby(level=0).size().median()
    return 252.0 * float(per_day)


def run(df: pd.DataFrame, sig: pd.DataFrame, cfg: EngineConfig = EngineConfig()) -> Result:
    n = len(df)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    atr = atr_fn(df, cfg.atr_len).to_numpy(float)
    tgt = sig["target"].to_numpy(float) if "target" in sig else np.full(n, np.nan)
    s_stop = sig["stop"].to_numpy(float) if "stop" in sig else np.full(n, np.nan)
    s_tp = sig["tp"].to_numpy(float) if "tp" in sig else np.full(n, np.nan)
    s_size = sig["size"].to_numpy(float) if "size" in sig else np.ones(n)
    s_open = sig["open_target"].to_numpy(float) if "open_target" in sig else np.full(n, np.nan)
    dte = df["days_to_earnings"].to_numpy(float) if "days_to_earnings" in df else np.full(n, np.nan)
    dsd = df["days_since_dilution"].to_numpy(float) if "days_since_dilution" in df else np.full(n, np.nan)
    dil_open = df["dilution_at_open"].to_numpy(bool) if "dilution_at_open" in df else np.zeros(n, dtype=bool)
    lock = cfg.dilution_lockout_days or 0
    last_bar = is_last_bar_of_session(df.index) if cfg.eod_flat else np.zeros(n, dtype=bool)
    bpy = cfg.bars_per_year or infer_bars_per_year(df.index)
    slip = cfg.slippage_bps / 1e4
    idx = df.index

    cash = cfg.initial_cash
    shares = 0.0
    stop = tp = np.nan
    entry_px = entry_i = 0
    entry_cost = 0.0
    pending = None  # (target, stop, tp, size) decided at close of previous bar
    equity = np.empty(n)
    posarr = np.zeros(n)
    stoparr = np.full(n, np.nan)
    trades = []

    def fill_px(px, side):  # side +1 buy, -1 sell
        return px * (1 + slip * side)

    def close_pos(i, px, reason):
        nonlocal cash, shares, stop, tp
        side = -np.sign(shares)
        fpx = fill_px(px, side)
        cash += shares * fpx - abs(shares) * cfg.commission_per_share
        pnl = shares * (fpx - entry_px) - 2 * abs(shares) * cfg.commission_per_share
        trades.append(dict(
            entry_time=idx[entry_i], exit_time=idx[i], side=int(np.sign(shares)), shares=abs(shares),
            entry_px=entry_px, exit_px=fpx, pnl=pnl, ret=pnl / entry_cost if entry_cost else 0.0,
            bars=i - entry_i, reason=reason,
        ))
        shares = 0.0
        stop = tp = np.nan

    def open_pos(i, direction, px, p_stop, p_tp, p_size):
        nonlocal cash, shares, stop, tp, entry_px, entry_i, entry_cost
        fpx = fill_px(px, direction)
        eq = cash
        budget = eq * cfg.alloc * (p_size if np.isfinite(p_size) else 1.0)
        # stop: strategy-provided, else ATR-based (ATR known at the prior close)
        st = p_stop
        a = atr[i - 1] if i > 0 else np.nan
        if not np.isfinite(st) and cfg.stop_atr_mult and np.isfinite(a):
            st = px - direction * cfg.stop_atr_mult * a
        if np.isfinite(st) and (st - fpx) * direction >= 0:
            st = np.nan  # stop already through the fill: ignore
        qty = budget / fpx
        if cfg.risk_per_trade and np.isfinite(st):
            qty = min(qty, eq * cfg.risk_per_trade / abs(fpx - st))
        if cfg.integer_shares:
            qty = np.floor(qty)
        if qty <= 0:
            return
        shares = direction * qty
        cash -= shares * fpx + qty * cfg.commission_per_share
        entry_px, entry_i, entry_cost = fpx, i, qty * fpx
        stop = st
        tp = p_tp
        if not np.isfinite(tp) and cfg.take_profit_pct:
            tp = fpx * (1 + direction * cfg.take_profit_pct)

    for i in range(n):
        # 1) execute pending signal at the open
        if pending is not None:
            p_t, p_stop, p_tp, p_size = pending
            pending = None
            if p_t > 0 and dil_open[i] and (lock or cfg.dilution_exit):
                p_t = 0.0  # filing landed overnight: cancel the buy
            cur = np.sign(shares)
            if p_t != cur:
                if cur != 0:
                    close_pos(i, o[i], "signal")
                if p_t != 0:
                    open_pos(i, int(p_t), o[i], p_stop, p_tp, p_size)
        if cfg.dilution_exit and dil_open[i] and shares > 0:
            close_pos(i, o[i], "dilution")
        ot = s_open[i]
        if np.isfinite(ot):
            ot = float(np.sign(ot))
            if ot < 0 and not cfg.allow_short:
                ot = 0.0
            pre_earn = cfg.earnings_flat_days is not None and np.isfinite(dte[i]) and 1 <= dte[i] <= cfg.earnings_flat_days
            cur = np.sign(shares)
            if ot != cur and not (ot != 0 and (pre_earn or last_bar[i])):
                if cur != 0:
                    close_pos(i, o[i], "signal")
                if ot != 0:
                    open_pos(i, int(ot), o[i], s_stop[i], s_tp[i], s_size[i])

        # 2) intrabar stop / take-profit
        if shares > 0:
            if np.isfinite(stop) and l[i] <= stop:
                close_pos(i, min(o[i], stop), "stop")
            elif np.isfinite(tp) and h[i] >= tp:
                close_pos(i, max(o[i], tp), "target")
        elif shares < 0:
            if np.isfinite(stop) and h[i] >= stop:
                close_pos(i, max(o[i], stop), "stop")
            elif np.isfinite(tp) and l[i] <= tp:
                close_pos(i, min(o[i], tp), "target")

        if shares < 0:
            cash -= abs(shares) * c[i] * cfg.borrow_rate_annual / bpy

        # 3) calendar exits at the close
        earn_block = cfg.earnings_flat_days is not None and np.isfinite(dte[i]) and 1 <= dte[i] <= cfg.earnings_flat_days
        dil_block = lock > 0 and np.isfinite(dsd[i]) and dsd[i] < lock
        if shares != 0:
            if last_bar[i]:
                close_pos(i, c[i], "eod")
            elif earn_block:
                close_pos(i, c[i], "earnings")
            elif cfg.max_hold_bars and i - entry_i >= cfg.max_hold_bars:
                close_pos(i, c[i], "time")

        # 4) trailing stop ratchet at the close
        if shares != 0 and cfg.trail_atr_mult and np.isfinite(atr[i]):
            d = np.sign(shares)
            new = c[i] - d * cfg.trail_atr_mult * atr[i]
            if not np.isfinite(stop) or (new - stop) * d > 0:
                stop = new

        equity[i] = cash + shares * c[i]
        posarr[i] = shares
        stoparr[i] = stop if shares != 0 else np.nan

        # 5) read the signal at the close -> order for next open
        t = tgt[i]
        if np.isfinite(t):
            t = float(np.sign(t))
            if t < 0 and not cfg.allow_short:
                t = 0.0
            cur = np.sign(shares)
            if t != 0 and t != cur and (earn_block or last_bar[i]):
                t = 0.0  # no new exposure into the event / overnight
            if t > 0 and cur <= 0 and dil_block:
                t = 0.0  # no new longs while fresh supply is hitting the tape
            if t != cur:
                # on the final bar this surfaces in final_state for live trading
                pending = (t, s_stop[i], s_tp[i], s_size[i])

    if shares != 0 and n:  # report the open trade marked at the last close (cash untouched)
        mtm = c[-1] * (1 - slip * np.sign(shares))
        pnl = shares * (mtm - entry_px)
        trades.append(dict(entry_time=idx[entry_i], exit_time=idx[-1], side=int(np.sign(shares)), shares=abs(shares),
                           entry_px=entry_px, exit_px=mtm, pnl=pnl, ret=pnl / entry_cost if entry_cost else 0.0,
                           bars=n - 1 - entry_i, reason="open"))
    tr = pd.DataFrame(trades, columns=[
        "entry_time", "exit_time", "side", "shares", "entry_px", "exit_px", "pnl", "ret", "bars", "reason"])
    final = dict(
        shares=shares, stop=stop, tp=tp, entry_px=entry_px if shares else np.nan,
        entry_time=idx[entry_i] if shares else None,
        pending_target=None if pending is None else pending[0],
        pending_stop=None if pending is None else pending[1],
        last_time=idx[-1] if n else None, equity=equity[-1] if n else cfg.initial_cash,
    )
    return Result(pd.Series(equity, index=idx, name="equity"), pd.Series(posarr, index=idx, name="shares"), tr, cfg, final,
                  pd.Series(stoparr, index=idx, name="stop"))


def config_dict(cfg: EngineConfig) -> dict:
    return asdict(cfg)
