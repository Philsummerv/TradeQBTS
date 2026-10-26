"""Live paper-trading loop.

The live decision is produced by running the *same* backtest engine over
recent history and reading its final state, so paper trading cannot drift
from the logic that was validated. The runner then reconciles the broker
position to that state.

By default it only acts on FRESH entries (a signal on the latest closed bar);
if the model has been in a trade for days when you start, it waits rather than
joining late. Exits are always honoured.
"""
from __future__ import annotations

import csv
import logging
import math
import time

import numpy as np
import pandas as pd

from ..config import INTRADAY, PAPER_DIR, TICKER, TZ
from ..data import (add_dilution_columns, add_earnings_columns, bar_times, build_dataset, dilution_times,
                    earnings_reaction_dates, load_filings)
from ..engine import EngineConfig
from ..features import atr
from ..research import backtest
from ..strategies import get
from .broker import Broker

log = logging.getLogger(__name__)

BAR_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60}


def now_et() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


def drop_incomplete_bar(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or now_et()
    last = df.index[-1]
    if interval in INTRADAY:
        end = last + pd.Timedelta(minutes=BAR_MINUTES[interval])
        end = min(end, last.normalize() + pd.Timedelta(hours=16))
        return df.iloc[:-1] if end > now else df
    is_today = last.date() == now.date()
    return df.iloc[:-1] if is_today and (now.hour * 60 + now.minute) < 16 * 60 + 5 else df


def unseen_dilution(df: pd.DataFrame, interval: str, now: pd.Timestamp | None = None) -> pd.DatetimeIndex:
    """Dilution filings accepted after the last bar started. The engine acts on
    a filing at the NEXT bar's open, which does not exist yet in a live run."""
    now = now or now_et()
    t = dilution_times(load_filings(TICKER))
    start = bar_times(df.index[-1:], interval)[0][0]
    return t[(t > start) & (t <= now)]


def next_bar_start(last: pd.Timestamp, interval: str) -> pd.Timestamp:
    if interval not in INTRADAY:
        return last.normalize() + pd.offsets.BDay(1)
    nxt = last + pd.Timedelta(minutes=BAR_MINUTES[interval])
    if nxt >= last.normalize() + pd.Timedelta(hours=16):
        nxt = (last.normalize().tz_localize(None) + pd.offsets.BDay(1) + pd.Timedelta(hours=9, minutes=30)).tz_localize(TZ)
    return nxt


def next_open_signal(strategy, df: pd.DataFrame, interval: str, params: dict) -> tuple[float | None, float | None]:
    """`open_target` (and its stop) for the bar that has not opened yet.

    Appends a placeholder bar with no prices: strategies may only use
    pre-open information for `open_target`, which is exactly what exists now.
    """
    row = pd.DataFrame(np.nan, index=pd.DatetimeIndex([next_bar_start(df.index[-1], interval)]),
                       columns=[c for c in df.columns if c not in ("days_since_dilution", "dilution_at_open",
                                                                  "days_to_earnings", "days_since_earnings")])
    ext = pd.concat([df[row.columns], row])
    ext = add_earnings_columns(ext, earnings_reaction_dates(TICKER))
    ext = add_dilution_columns(ext, dilution_times(load_filings(TICKER)), interval)
    sig = strategy.signals(ext, **{**strategy.defaults, **params})
    if "open_target" not in sig or not np.isfinite(sig["open_target"].iloc[-1]):
        return None, None
    stop = sig["stop"].iloc[-1] if "stop" in sig else np.nan
    return float(sig["open_target"].iloc[-1]), (float(stop) if np.isfinite(stop) else None)


def journal(row: dict) -> None:
    path = PAPER_DIR / "journal.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_once(strategy_name: str, interval: str, params: dict, broker: Broker,
             cfg: EngineConfig = EngineConfig(), join_existing: bool = False, refresh: bool = True) -> dict:
    s = get(strategy_name)
    df = drop_incomplete_bar(build_dataset(interval, refresh=refresh), interval)
    res = backtest(s, df, params, cfg)
    fs = res.final_state
    ecfg = cfg.with_params(s.engine_params(params))
    bar = df.iloc[-1]
    price = float(bar["close"])
    fresh = fs["pending_target"] is not None
    model_side = int(fs["pending_target"]) if fresh else int(np.sign(fs["shares"]))

    if hasattr(broker, "mark"):
        broker.check_stops(TICKER, float(bar["low"]), float(bar["high"]))
        broker.mark(TICKER, price)
    cur = broker.position(TICKER)
    cur_side = int(np.sign(cur))
    dil_note = None
    ot, ot_stop = next_open_signal(s, df, interval, params)
    if ot is not None and (ot >= 0 or ecfg.allow_short) and int(np.sign(ot)) != model_side:
        model_side, fresh = int(np.sign(ot)), True  # order queued for the next open
        fs["pending_stop"] = ot_stop
    if model_side > 0 and (ecfg.dilution_exit or (fresh and ecfg.dilution_lockout_days)) and len(unseen_dilution(df, interval)):
        dil_note = "dilution_exit" if cur_side > 0 else "dilution_skip"  # filing landed after the last bar
        model_side, fresh = 0, False
    action, qty = "hold", 0.0

    if model_side != cur_side:
        if model_side == 0:
            action, qty = "exit", -cur
        elif not fresh and not join_existing:
            action = "wait_for_fresh_entry"
        else:
            stop = fs["pending_stop"] if fresh else fs["stop"]
            if (stop is None or not np.isfinite(stop)) and ecfg.stop_atr_mult:
                stop = price - model_side * ecfg.stop_atr_mult * float(atr(df, ecfg.atr_len).iloc[-1])
            stop = float(stop) if stop is not None and np.isfinite(stop) else None
            eq = broker.equity()
            size = 1.0
            sig = s.signals(df, **{**s.defaults, **params})
            if "size" in sig and np.isfinite(sig["size"].iloc[-1]):
                size = float(sig["size"].iloc[-1])
            n = eq * ecfg.alloc * size / price
            if ecfg.risk_per_trade and stop:
                n = min(n, eq * ecfg.risk_per_trade / abs(price - stop))
            target_qty = model_side * math.floor(n)
            qty = target_qty - cur
            action = "enter_long" if model_side > 0 else "enter_short"
            if qty:
                broker.market_order(TICKER, qty, price, stop=stop)
            fs["stop"] = stop
        if action == "exit" and qty:
            broker.market_order(TICKER, qty, price)
    elif cur != 0 and fs["stop"] is not None and np.isfinite(fs["stop"]):
        broker.set_stop(TICKER, cur, float(fs["stop"]))
        action = "update_stop"
    if dil_note and action in ("exit", "hold"):
        action = dil_note

    row = dict(
        run_time=now_et().isoformat(timespec="seconds"), strategy=strategy_name, interval=interval,
        bar_time=str(df.index[-1]), close=price, model_side=model_side, fresh_signal=fresh,
        position_before=cur, action=action, qty=qty,
        stop=None if fs["stop"] is None or not np.isfinite(fs["stop"]) else round(float(fs["stop"]), 4),
        equity=round(broker.equity(), 2),
    )
    journal(row)
    log.info("%s", row)
    return row


def market_open(t: pd.Timestamp) -> bool:
    return t.weekday() < 5 and (9 * 60 + 30) <= t.hour * 60 + t.minute < 16 * 60


def pre_open(t: pd.Timestamp) -> bool:
    """09:15-09:30 ET: time to queue orders for the open (e.g. after an overnight filing)."""
    return t.weekday() < 5 and (9 * 60 + 15) <= t.hour * 60 + t.minute < 9 * 60 + 30


def _bar_loop(interval: str, step_fn, until: str | None = None) -> None:
    """Call step_fn() ~30s after each bar closes during market hours, plus once
    pre-open (09:20 ET) to queue open orders. With `until` ("HH:MM" ET) the loop
    returns after that time, so a daily scheduled task ends by itself."""
    step = BAR_MINUTES[interval]
    stop_at = None
    if until:
        hh, mm = map(int, until.split(":"))
        stop_at = now_et().normalize() + pd.Timedelta(hours=hh, minutes=mm)
    while True:
        t = now_et()
        if stop_at is not None and t >= stop_at:
            return
        if market_open(t - pd.Timedelta(minutes=1)) or pre_open(t):
            try:
                step_fn()
            except Exception:
                log.exception("paper run failed")
        t = now_et()
        mins = t.hour * 60 + t.minute - 570  # bars are aligned to the 09:30 open
        nxt = (mins // step + 1) * step + 570
        wake = t.normalize() + pd.Timedelta(minutes=nxt, seconds=30)
        pre = t.normalize() + pd.Timedelta(hours=9, minutes=20)
        if t < pre:
            wake = pre
        if stop_at is not None:
            wake = min(wake, stop_at)
        _sleep_until(wake)


def _sleep_until(wake: pd.Timestamp) -> None:
    """Sleep in short steps against the wall clock. One long time.sleep() can run
    late after the PC resumes from standby, which would skip whole bars."""
    time.sleep(5.0)
    while (left := (wake - now_et()).total_seconds()) > 0:
        time.sleep(min(60.0, left))


def loop(strategy_name: str, interval: str, params: dict, broker: Broker, cfg: EngineConfig = EngineConfig(),
         join_existing: bool = False, until: str | None = None) -> None:
    """Intraday: wake ~30s after each bar closes during market hours."""
    if interval not in INTRADAY:
        raise ValueError("use --once from a scheduler for daily bars (run after 16:05 ET)")
    _bar_loop(interval, lambda: run_once(strategy_name, interval, params, broker, cfg, join_existing), until)


def run_shortlist(entries: list[dict], brokers: dict[str, Broker], cfg: EngineConfig = EngineConfig()) -> list[dict]:
    """One decision for every shortlist entry; data is downloaded once per interval."""
    rows, fresh = [], set()
    for e in entries:
        try:
            rows.append({"name": e["name"], **run_once(e["strategy"], e["interval"], e.get("params", {}), brokers[e["name"]],
                                                       cfg, refresh=e["interval"] not in fresh)})
            fresh.add(e["interval"])
        except Exception as exc:
            log.exception("%s failed", e["name"])
            rows.append({"name": e["name"], "error": f"{type(exc).__name__}: {exc}"})
    return rows


def loop_shortlist(entries: list[dict], brokers: dict[str, Broker], cfg: EngineConfig = EngineConfig(),
                   until: str | None = None) -> None:
    steps = sorted({BAR_MINUTES[e["interval"]] for e in entries})
    interval = next(k for k, v in BAR_MINUTES.items() if v == steps[0])  # wake on the fastest bar
    _bar_loop(interval, lambda: [log.warning("%s", r) for r in run_shortlist(entries, brokers, cfg)], until)
