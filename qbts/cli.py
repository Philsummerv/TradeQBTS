"""Command line: python -m qbts <command> ..."""
from __future__ import annotations

import argparse
import ast
import json
import logging
import sys

import pandas as pd

from .config import REPORTS_DIR
from .engine import EngineConfig


def _params(items: list[str] | None) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def _cfg(a) -> EngineConfig:
    return EngineConfig(initial_cash=a.cash, slippage_bps=a.slippage_bps,
                        earnings_flat_days=None if a.hold_earnings else 1,
                        dilution_lockout_days=a.dilution_lockout or None, dilution_exit=a.dilution_exit)


def _fmt(m: dict) -> str:
    return "\n".join(f"  {k:<18} {v:.4f}" if isinstance(v, float) else f"  {k:<18} {v}" for k, v in m.items())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="qbts")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download/merge market data into data/")
    f.add_argument("--intervals", nargs="+", default=["1d", "1h", "15m", "5m"])

    sub.add_parser("list", help="list strategies")

    dl = sub.add_parser("dilution", help="SEC offering/shelf filings and how QBTS traded after them")
    dl.add_argument("--kinds", nargs="+", default=["offering", "shelf"], choices=["offering", "shelf", "resale"])
    dl.add_argument("--refresh", action="store_true", help="re-download filings from EDGAR")

    def common(p, strategy=True):
        if strategy:
            p.add_argument("strategy")
        p.add_argument("--interval", default="1d")
        p.add_argument("--param", "-p", action="append", help="key=value (repeatable)")
        p.add_argument("--cash", type=float, default=100_000)
        p.add_argument("--slippage-bps", type=float, default=10.0)
        p.add_argument("--hold-earnings", action="store_true", help="do not flatten before earnings")
        p.add_argument("--dilution-lockout", type=int, default=0, metavar="N",
                       help="no new longs for N sessions after an SEC offering/shelf filing")
        p.add_argument("--dilution-exit", action="store_true", help="sell longs at the open after a dilution filing")
        p.add_argument("--refresh", action="store_true", help="re-download data first")

    b = sub.add_parser("backtest", help="single backtest with given params")
    common(b)
    b.add_argument("--trades", action="store_true", help="print the trade list")

    s = sub.add_parser("sweep", help="in-sample parameter grid (sensitivity only)")
    common(s)

    w = sub.add_parser("walkforward", help="walk-forward validation of one strategy")
    common(w)
    w.add_argument("--train-days", type=int)
    w.add_argument("--test-days", type=int)
    w.add_argument("--objective", default="sharpe")
    w.add_argument("--min-trades", type=int, default=5)

    lb = sub.add_parser("leaderboard", help="walk-forward every strategy for an interval and write reports/")
    common(lb, strategy=False)
    lb.add_argument("--only", nargs="+", help="subset of strategy names")
    lb.add_argument("--min-trades", type=int, default=5, help="min trades in a train window to accept params")

    pp = sub.add_parser("paper", help="paper trade a strategy")
    common(pp)
    pp.add_argument("--broker", choices=["sim", "alpaca"], default="sim")
    pp.add_argument("--loop", action="store_true", help="intraday: keep running every bar")
    pp.add_argument("--join-existing", action="store_true", help="enter a trade the model is already in")
    pp.add_argument("--best", action="store_true", help="use params from reports/<interval>/best_params.json")

    ps = sub.add_parser("paper-shortlist", help="paper trade every strategy in paper_shortlist.json, one account each")
    ps.add_argument("--config", default="paper_shortlist.json")
    ps.add_argument("--broker", choices=["sim", "alpaca"], default="sim")
    ps.add_argument("--loop", action="store_true", help="keep running every bar during market hours")
    ps.add_argument("--until", default=None, metavar="HH:MM", help="with --loop: exit after this ET time (e.g. 16:05)")
    ps.add_argument("--slippage-bps", type=float, default=10.0)

    d = sub.add_parser("dashboard", help="local web UI: live backtest replay and walk-forward progress")
    d.add_argument("--port", type=int, default=8050)
    d.add_argument("--no-browser", action="store_true")

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    from . import data, research
    from .strategies import REGISTRY, for_interval, get

    if a.cmd == "fetch":
        data.fetch_all(tuple(a.intervals))
        for iv in a.intervals:
            d = data.load("QBTS", iv)
            print(f"QBTS {iv}: {len(d)} bars {d.index[0]} -> {d.index[-1]}")
        return

    if a.cmd == "paper-shortlist":
        from .config import ROOT
        from .paper.broker import AlpacaBroker, SimBroker
        from .paper.runner import loop_shortlist, run_shortlist

        conf = json.loads((ROOT / a.config).read_text())
        entries = conf["strategies"]
        if a.broker == "alpaca" and len(entries) > 1:
            sys.exit("one Alpaca paper account holds one net QBTS position: use --broker sim, or one strategy per account")
        brokers = {e["name"]: AlpacaBroker() if a.broker == "alpaca"
                   else SimBroker(f"sim_{e['name']}", conf.get("cash", 100_000), a.slippage_bps) for e in entries}
        cfg = EngineConfig(slippage_bps=a.slippage_bps)
        if a.loop:
            loop_shortlist(entries, brokers, cfg, a.until)
        else:
            print(json.dumps(run_shortlist(entries, brokers, cfg), indent=2, default=str))
        return

    if a.cmd == "dashboard":
        from .dashboard.server import serve
        serve(port=a.port, open_browser=not a.no_browser)
        return

    if a.cmd == "dilution":
        filings = data.load_filings(refresh=a.refresh)
        ev, summ = research.dilution_event_study(data.build_dataset("1d"), filings, tuple(a.kinds))
        out = REPORTS_DIR / "dilution_event_study.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(f"# Dilution event study (QBTS, daily)\n\nkinds: {', '.join(a.kinds)}\n\n"
                       f"## Events\n\n{ev.round(4).to_markdown(index=False)}\n\n"
                       f"## Summary vs all days\n\n{summ.round(4).to_markdown(index=False)}\n")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(ev.round(3).to_string(index=False))
            print()
            print(summ.round(3).to_string(index=False))
        print(f"\nwritten {out}")
        return

    if a.cmd == "list":
        for st in REGISTRY.values():
            print(f"{st.name:<18} {st.horizon:<8} {','.join(st.intervals):<14} {len(st.param_sets()):>4} params  {st.description}")
        return

    cfg = _cfg(a)
    df = data.build_dataset(a.interval, refresh=a.refresh)
    params = _params(a.param)

    if a.cmd == "backtest":
        st = get(a.strategy)
        res = research.backtest(st, df, params, cfg)
        print(f"{st.name} on {a.interval} {df.index[0]} -> {df.index[-1]}")
        print(_fmt(research.evaluate(res)))
        if a.trades:
            with pd.option_context("display.width", 200, "display.max_rows", 500):
                print(res.trades)
    elif a.cmd == "sweep":
        with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 100):
            print(research.sweep(get(a.strategy), df, cfg).head(30).to_string(index=False, float_format="%.3f"))
    elif a.cmd == "walkforward":
        kw = {**research.WF_DEFAULTS.get(a.interval, {})}
        if a.train_days:
            kw["train_days"] = a.train_days
        if a.test_days:
            kw["test_days"] = a.test_days
        wf = research.walk_forward(get(a.strategy), df, cfg, objective=a.objective, min_trades=a.min_trades, **kw)
        with pd.option_context("display.width", 250, "display.max_colwidth", 120):
            print(wf.folds.to_string(index=False))
        print("\nOut-of-sample:")
        print(_fmt(wf.metrics))
        print("latest params:", json.dumps(wf.last_params, default=str))
    elif a.cmd == "leaderboard":
        strategies = [get(n) for n in a.only] if a.only else for_interval(a.interval)
        if "buy_hold" in REGISTRY and REGISTRY["buy_hold"] not in strategies:
            strategies.append(REGISTRY["buy_hold"])
        table, wfs = research.leaderboard(df, a.interval, cfg, strategies, min_trades=a.min_trades)
        research.write_report(a.interval, table, wfs, df, cfg)
        print((REPORTS_DIR / a.interval / "leaderboard.md").read_text(encoding="utf-8"))
    elif a.cmd == "paper":
        from .paper.broker import AlpacaBroker, SimBroker
        from .paper.runner import loop, run_once

        if a.best:
            best = json.loads((REPORTS_DIR / a.interval / "best_params.json").read_text())
            params = {**best[a.strategy], **params}
        broker = AlpacaBroker() if a.broker == "alpaca" else SimBroker(f"sim_{a.strategy}_{a.interval}", a.cash, a.slippage_bps)
        if a.loop:
            loop(a.strategy, a.interval, params, broker, cfg, a.join_existing)
        else:
            print(json.dumps(run_once(a.strategy, a.interval, params, broker, cfg, a.join_existing), indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
