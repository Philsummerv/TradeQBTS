"""Backtest, parameter sweep, walk-forward validation and the leaderboard."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import metrics as M
from .config import REPORTS_DIR
from .engine import EngineConfig, Result, run
from .strategies import Strategy, for_interval

log = logging.getLogger(__name__)


def backtest(strategy: Strategy, df: pd.DataFrame, params: dict | None = None,
             cfg: EngineConfig = EngineConfig(), sig: pd.DataFrame | None = None) -> Result:
    params = {**strategy.defaults, **(params or {})}
    if sig is None:
        sig = strategy.signals(df, **params)
    return run(df, sig, cfg.with_params(strategy.engine_params(params)))


def evaluate(res: Result) -> dict:
    return M.summarize(res.equity, res.trades, res.position)


def sweep(strategy: Strategy, df: pd.DataFrame, cfg: EngineConfig = EngineConfig()) -> pd.DataFrame:
    """In-sample grid. Useful for seeing how sensitive a family is to its
    parameters -- NOT for choosing parameters (use walk_forward)."""
    rows = []
    for p in strategy.param_sets():
        res = backtest(strategy, df, p, cfg)
        rows.append({**{f"p_{k}": v for k, v in p.items() if k in strategy.grid}, **evaluate(res)})
    return pd.DataFrame(rows).sort_values("sharpe", ascending=False)


def _session_bounds(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    days = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return pd.DatetimeIndex(np.unique(days))


def _day_mask(idx, start_day, end_day):
    days = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    return (days >= start_day) & (days < end_day)


def _score(m: dict, objective: str, min_trades: int) -> float:
    if m["n_trades"] < min_trades:
        return -np.inf
    v = m.get(objective, np.nan)
    return -np.inf if v is None or not np.isfinite(v) else float(v)


@dataclass
class WalkForward:
    strategy: str
    oos_equity: pd.Series
    oos_trades: pd.DataFrame
    folds: pd.DataFrame
    metrics: dict
    n_trials: int
    last_params: dict


def walk_forward(strategy: Strategy, df: pd.DataFrame, cfg: EngineConfig = EngineConfig(),
                 train_days: int = 252, test_days: int = 63, objective: str = "sharpe",
                 min_trades: int = 5, anchored: bool = False, progress=None) -> WalkForward:
    """Rolling (or anchored) walk-forward optimisation.

    For each fold the parameter set with the best train-window `objective`
    is applied, unseen, to the following `test_days` sessions. Indicators are
    computed once on the full history; they are causal, so a test window
    sees properly warmed-up values without peeking forward.

    `progress(event: dict)` is called as folds complete (used by the dashboard).
    """
    emit = progress or (lambda e: None)
    min_trades = strategy.wf.get("min_trades", min_trades)
    psets = strategy.param_sets()
    sigs = [strategy.signals(df, **p) for p in psets]
    days = _session_bounds(df.index)
    folds, pieces, trades = [], [], []
    n_folds = max(0, -(-(len(days) - train_days) // test_days))
    emit(dict(type="wf_start", strategy=strategy.name, n_folds=n_folds, n_params=len(psets)))
    level = 1.0
    start = train_days
    while start < len(days):
        tr0 = days[0] if anchored else days[start - train_days]
        te0 = days[start]
        te1 = days[min(start + test_days, len(days) - 1)] if start + test_days < len(days) else days[-1] + pd.Timedelta(days=1)
        trm = _day_mask(df.index, tr0, te0)
        tem = _day_mask(df.index, te0, te1)
        best, best_s = None, -np.inf
        if len(psets) == 1:  # nothing to select (e.g. buy & hold)
            best, best_s = psets[0], 0.0
        for p, s in zip(psets if len(psets) > 1 else [], sigs):
            r = run(df[trm], s[trm], cfg.with_params(strategy.engine_params(p)))
            sc = _score(evaluate(r), objective, min_trades)
            if sc > best_s:
                best, best_s = p, sc
        if best is None:  # nothing traded enough: stay flat for this fold
            eq = pd.Series(1.0, index=df.index[tem])
            folds.append(dict(train_start=tr0, test_start=te0, params=None, train_score=np.nan))
        else:
            k = psets.index(best)
            r = run(df[tem], sigs[k][tem], cfg.with_params(strategy.engine_params(best)))
            eq = r.equity / cfg.initial_cash
            trades.append(r.trades)
            m = evaluate(r)
            folds.append(dict(train_start=tr0, test_start=te0, train_score=best_s,
                              params=json.dumps({k: best[k] for k in strategy.grid}, default=str),
                              test_return=m["total_return"], test_sharpe=m["sharpe"], test_trades=m["n_trades"]))
        eq = eq * level
        level = float(eq.iloc[-1]) if len(eq) else level
        pieces.append(eq)
        emit(dict(type="fold", strategy=strategy.name, i=len(folds), n_folds=n_folds, **folds[-1],
                  equity=_daily_points(eq)))
        start += test_days
    if not pieces:
        raise ValueError("not enough history for one walk-forward fold")
    oos = pd.concat(pieces) * cfg.initial_cash  # fold curves are already chained
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame(columns=["pnl", "ret", "bars"])
    m = M.summarize(oos, tr)
    folds_df = pd.DataFrame(folds)
    last = json.loads(folds_df["params"].dropna().iloc[-1]) if folds_df["params"].notna().any() else {}
    m["param_stability"] = folds_df["params"].value_counts(normalize=True).iloc[0] if folds_df["params"].notna().any() else np.nan
    emit(dict(type="wf_done", strategy=strategy.name, metrics=m))
    return WalkForward(strategy.name, oos, tr, folds_df, m, len(psets), {**strategy.defaults, **last})


def _daily_points(eq: pd.Series) -> list:
    """[[epoch_seconds, value], ...] at session closes, wall-clock time as UTC."""
    if not len(eq):
        return []
    idx = eq.index.tz_localize(None) if eq.index.tz is not None else eq.index
    d = pd.Series(eq.values, index=idx.normalize()).groupby(level=0).last()
    return [[int(t.timestamp()), float(v)] for t, v in d.items()]


WF_DEFAULTS = {
    "1d": dict(train_days=252, test_days=63),
    "1h": dict(train_days=189, test_days=42),
    "15m": dict(train_days=30, test_days=10),
    "5m": dict(train_days=30, test_days=10),
}


def leaderboard(df: pd.DataFrame, interval: str, cfg: EngineConfig = EngineConfig(),
                strategies: list[Strategy] | None = None, cost_stress: float = 2.0,
                progress=None, **wf_kwargs) -> tuple[pd.DataFrame, dict[str, WalkForward]]:
    strategies = strategies or for_interval(interval)
    kw = {**WF_DEFAULTS.get(interval, {}), **wf_kwargs}
    emit = progress or (lambda e: None)
    emit(dict(type="lb_start", interval=interval, strategies=[s.name for s in strategies]))
    rows, wfs = [], {}
    for s in strategies:
        log.info("walk-forward %s on %s", s.name, interval)
        try:
            wf = walk_forward(s, df, cfg, progress=progress, **kw)
        except ValueError as exc:
            log.warning("%s: %s", s.name, exc)
            continue
        wfs[s.name] = wf
        emit(dict(type="phase", strategy=s.name, phase="2x-cost stress test + grid robustness"))
        stressed = walk_forward(s, df, EngineConfig(**{**cfg.__dict__, "slippage_bps": cfg.slippage_bps * cost_stress}), **kw)
        grid_sharpes = [evaluate(backtest(s, df, p, cfg))["sharpe"] for p in s.param_sets()]
        rows.append(dict(
            strategy=s.name, horizon=s.horizon,
            oos_sharpe=wf.metrics["sharpe"], oos_cagr=wf.metrics["cagr"], oos_total=wf.metrics["total_return"],
            oos_maxdd=wf.metrics["max_drawdown"], oos_trades=wf.metrics["n_trades"],
            win_rate=wf.metrics["win_rate"], profit_factor=wf.metrics["profit_factor"],
            avg_trade=wf.metrics["avg_trade_ret"], avg_bars=wf.metrics["avg_bars_held"],
            sharpe_ci90=M.block_bootstrap_sharpe(M.daily_returns(wf.oos_equity)),
            oos_sharpe_stress=stressed.metrics["sharpe"],
            grid_median_is_sharpe=float(np.nanmedian(grid_sharpes)),
            param_stability=wf.metrics["param_stability"], n_params=wf.n_trials,
            last_params=json.dumps({k: wf.last_params.get(k) for k in s.grid}, default=str),
        ))
        emit(dict(type="strategy_done", row=rows[-1]))
    lb = pd.DataFrame(rows)
    if len(lb):
        def _sr(r):
            return r.mean() / r.std() if r.std() > 0 else 0.0
        trial_sr = np.array([_sr(M.daily_returns(w.oos_equity)) for w in wfs.values()])
        lb["dsr"] = [M.deflated_sharpe(M.daily_returns(wfs[n].oos_equity), len(lb), trial_sr) for n in lb.strategy]
        lb = lb.sort_values("oos_sharpe", ascending=False).reset_index(drop=True)
    return lb, wfs


def write_report(interval: str, lb: pd.DataFrame, wfs: dict[str, WalkForward], df: pd.DataFrame, cfg: EngineConfig) -> None:
    out = REPORTS_DIR / interval
    out.mkdir(parents=True, exist_ok=True)
    lb.to_csv(out / "leaderboard.csv", index=False)
    for name, wf in wfs.items():
        wf.folds.to_csv(out / f"folds_{name}.csv", index=False)
        wf.oos_trades.to_csv(out / f"trades_{name}.csv", index=False)
    best = {name: wf.last_params for name, wf in wfs.items()}
    (out / "best_params.json").write_text(json.dumps(best, indent=2, default=str))

    fmt = lb.copy()
    for col in ["oos_cagr", "oos_total", "oos_maxdd", "win_rate", "avg_trade"]:
        fmt[col] = fmt[col].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
    for col in ["oos_sharpe", "oos_sharpe_stress", "grid_median_is_sharpe", "profit_factor", "dsr", "avg_bars", "param_stability"]:
        fmt[col] = fmt[col].map(lambda v: f"{v:.2f}" if pd.notna(v) else "")
    fmt["sharpe_ci90"] = fmt["sharpe_ci90"].map(lambda t: f"[{t[0]:.2f}, {t[1]:.2f}]")
    cols = ["strategy", "oos_sharpe", "sharpe_ci90", "dsr", "oos_cagr", "oos_maxdd", "oos_trades", "win_rate",
            "profit_factor", "avg_trade", "oos_sharpe_stress", "grid_median_is_sharpe", "param_stability"]
    first = min(wf.oos_equity.index[0] for wf in wfs.values())
    md = [f"# Walk-forward leaderboard - QBTS {interval}", "",
          f"Data: {df.index[0]} -> {df.index[-1]} ({len(df)} bars). OOS window starts {first}.",
          f"Costs: {cfg.slippage_bps:.0f} bps slippage per side; stress column = 2x. "
          "Earnings: flat the session before each report unless noted.", "",
          fmt[cols].to_markdown(index=False), "",
          "- **oos_*** metrics are stitched out-of-sample walk-forward results (params picked on the prior window only).",
          "- **dsr**: Deflated Sharpe - probability the OOS Sharpe beats the best of N skill-less strategies. >0.95 is the bar.",
          "- **grid_median_is_sharpe**: median in-sample Sharpe across the whole grid; a family that only works for one combo is fragile.",
          "- **param_stability**: share of folds that picked the most common params.", ""]
    (out / "leaderboard.md").write_text("\n".join(md), encoding="utf-8")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(11, 6))
        for name in lb.strategy.head(6):
            e = wfs[name].oos_equity
            ax.plot(e.index, e / e.iloc[0], label=name, lw=1.4 if name != "buy_hold" else 2.2)
        if "buy_hold" in wfs and "buy_hold" not in list(lb.strategy.head(6)):
            e = wfs["buy_hold"].oos_equity
            ax.plot(e.index, e / e.iloc[0], label="buy_hold", lw=2.2, color="black")
        ax.set_yscale("log")
        ax.set_title(f"QBTS {interval}: walk-forward out-of-sample equity (log)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out / "oos_equity.png", dpi=120)
        plt.close(fig)
    except Exception as exc:
        log.warning("plot failed: %s", exc)


# ---------------------------------------------------------------- dilution event study

def dilution_event_study(daily: pd.DataFrame, filings: pd.DataFrame, kinds=("offering", "shelf"),
                         horizons=(1, 5, 10, 20)) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How QBTS traded around each dilution filing (daily bars).

    Events are grouped by reaction day (the session that first trades on the
    news). For each: the return into the event, the gap at the reaction open,
    the reaction-day return, and forward returns from the reaction-day CLOSE.
    The summary compares event means with the unconditional mean over every
    day for the same window, and subtracts the peer-basket move (IONQ/RGTI)
    to strip out sector swings.
    """
    from .data import add_dilution_columns, dilution_times

    d = add_dilution_columns(daily[["open", "high", "low", "close"]].join(
        daily[[c for c in ("ionq_close", "rgti_close") if c in daily]]), dilution_times(filings, kinds), "1d")
    c, o = d["close"], d["open"]
    basket = d[[x for x in ("ionq_close", "rgti_close") if x in d]].pct_change().mean(axis=1) if "ionq_close" in d else None
    react = d.index[d["days_since_dilution"].eq(0) & d["days_since_dilution"].shift(1).ne(0)]
    f = filings[filings["kind"].isin(kinds)].copy()
    f["accepted"] = pd.to_datetime(f["accepted"])
    rows = []
    for t in react:
        i = d.index.get_loc(t)
        if i < 5:
            continue
        mine = f[(f["accepted"] <= t + pd.Timedelta(hours=16)) & (f["accepted"] > d.index[i - 1] + pd.Timedelta(hours=16))]
        r = dict(reaction_day=t.date(), forms=" ".join(sorted(set(mine["form"]))),
                 accepted=mine["accepted"].min().strftime("%m-%d %H:%M") if len(mine) else "",
                 ret_prior5=c.iloc[i - 1] / c.iloc[i - 6] - 1, gap=o.iloc[i] / c.iloc[i - 1] - 1,
                 day0=c.iloc[i] / c.iloc[i - 1] - 1)
        for h in horizons:
            if i + h < len(d):
                r[f"fwd{h}"] = c.iloc[i + h] / c.iloc[i] - 1
                if basket is not None:
                    r[f"fwd{h}_xpeer"] = r[f"fwd{h}"] - ((1 + basket.iloc[i + 1:i + h + 1]).prod() - 1)
        rows.append(r)
    ev = pd.DataFrame(rows)
    summ = []
    for col in ["gap", "day0", *[f"fwd{h}" for h in horizons], *[f"fwd{h}_xpeer" for h in horizons]]:
        if col not in ev:
            continue
        if col == "gap":
            base = o / c.shift(1) - 1
        elif col == "day0":
            base = c.pct_change()
        else:
            h = int(col[3:].split("_")[0])
            base = c.shift(-h) / c - 1
            if col.endswith("xpeer") and basket is not None:
                base = base - ((1 + basket).rolling(h).apply(np.prod, raw=True).shift(-h) - 1)
        x = ev[col].dropna()
        summ.append(dict(window=col, events=len(x), mean=x.mean(), median=x.median(), hit_rate_down=(x < 0).mean(),
                         all_days_mean=base.mean(), t_stat=(x.mean() - base.mean()) / (x.std(ddof=1) / np.sqrt(len(x)))
                         if len(x) > 2 else np.nan))
    return ev, pd.DataFrame(summ)
