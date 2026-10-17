from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Strategy:
    """A named signal function plus its parameter space.

    `fn(df, **params) -> DataFrame[target, stop?, tp?, size?]`. Params whose
    names match EngineConfig fields (e.g. trail_atr_mult, max_hold_bars) are
    routed to the engine automatically.
    """
    name: str
    fn: Callable[..., pd.DataFrame]
    defaults: dict
    grid: dict
    horizon: str  # "swing" (multi-day holds) or "intraday" (flat every close)
    description: str = ""
    intervals: tuple = ("1d", "1h")
    engine: dict = field(default_factory=dict)  # fixed engine overrides
    wf: dict = field(default_factory=dict)  # walk-forward overrides, e.g. min_trades for rare-event strategies

    def signals(self, df: pd.DataFrame, **params) -> pd.DataFrame:
        p = {**self.defaults, **params}
        return self.fn(df, **p)

    def param_sets(self) -> list[dict]:
        if not self.grid:
            return [dict(self.defaults)]
        keys = list(self.grid)
        return [{**self.defaults, **dict(zip(keys, vals))} for vals in itertools.product(*self.grid.values())]

    def engine_params(self, params: dict) -> dict:
        p = {**self.defaults, **params}
        return {**self.engine, **p}


REGISTRY: dict[str, Strategy] = {}


def register(strategy: Strategy) -> Strategy:
    REGISTRY[strategy.name] = strategy
    return strategy


def frame(index, target, stop=None, tp=None, size=None) -> pd.DataFrame:
    out = pd.DataFrame({"target": np.asarray(target, float)}, index=index)
    if stop is not None:
        out["stop"] = np.asarray(stop, float)
    if tp is not None:
        out["tp"] = np.asarray(tp, float)
    if size is not None:
        out["size"] = np.asarray(size, float)
    return out


def _b(x, n) -> np.ndarray:
    if x is None:
        return np.zeros(n, dtype=bool)
    return pd.Series(x).fillna(False).to_numpy(bool)


def events(long_entry, long_exit, short_entry=None, short_exit=None) -> np.ndarray:
    """Turn entry/exit conditions into an engine target array.

    Entries are emitted on every bar their condition holds (so the engine can
    re-enter after a stop-out); exits are emitted only while the strategy is
    on that side, so a long-exit condition never flattens a short. NaN means
    "no instruction".
    """
    n = len(long_entry)
    le, lx, se, sx = _b(long_entry, n), _b(long_exit, n), _b(short_entry, n), _b(short_exit, n)
    out = np.full(n, np.nan)
    state = 0
    for i in range(n):
        if state == 1 and lx[i]:
            state, out[i] = 0, 0
        elif state == -1 and sx[i]:
            state, out[i] = 0, 0
        if le[i] and not lx[i]:
            state, out[i] = 1, 1
        elif se[i] and not sx[i]:
            state, out[i] = -1, -1
    return out
