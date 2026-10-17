"""Local web dashboard: watch backtests replay bar by bar and walk-forward /
leaderboard runs stream their folds live.

    python -m qbts dashboard            -> http://127.0.0.1:8050
"""
from __future__ import annotations

import json
import math
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from .. import data, metrics as M, research
from ..config import PAPER_DIR, REPORTS_DIR
from ..engine import EngineConfig
from ..strategies import REGISTRY, for_interval, get

STATIC = Path(__file__).parent / "static"
app = FastAPI(title="QBTS research dashboard")
_datasets: dict[str, pd.DataFrame] = {}
_lock = threading.Lock()


def clean(o):
    """JSON-safe: NaN/inf -> None, numpy/pandas scalars -> python."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (pd.Timestamp,)):
        return str(o)
    return o


def epoch(idx: pd.DatetimeIndex) -> list[int]:
    """Exchange wall-clock time encoded as UTC seconds (what the chart displays)."""
    wall = idx.tz_localize(None) if idx.tz is not None else idx
    return (wall.values.astype("datetime64[s]").astype(np.int64)).tolist()


def dataset(interval: str, refresh: bool = False) -> pd.DataFrame:
    with _lock:
        if refresh or interval not in _datasets:
            _datasets[interval] = data.build_dataset(interval, refresh=refresh)
        return _datasets[interval]


def best_params() -> dict:
    out = {}
    for d in REPORTS_DIR.glob("*/best_params.json"):
        try:
            out[d.parent.name] = json.loads(d.read_text())
        except Exception:
            pass
    return out


class RunSpec(BaseModel):
    strategy: str | None = None
    interval: str = "1d"
    params: dict = {}
    slippage_bps: float = 10.0
    hold_earnings: bool = False
    dilution_lockout_days: int = 0
    dilution_exit: bool = False
    start: str | None = None  # replay window start date (YYYY-MM-DD)
    cash: float = 100_000.0
    refresh: bool = False
    kind: str = "walkforward"  # jobs: walkforward | leaderboard
    only: list[str] | None = None


def cfg_of(spec: RunSpec) -> EngineConfig:
    return EngineConfig(initial_cash=spec.cash, slippage_bps=spec.slippage_bps,
                        earnings_flat_days=None if spec.hold_earnings else 1,
                        dilution_lockout_days=spec.dilution_lockout_days or None, dilution_exit=spec.dilution_exit)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/meta")
def meta():
    intervals = sorted({p.parent.name for p in data.DATA_DIR.glob("*/QBTS.parquet")},
                       key=lambda s: ["1d", "1h", "30m", "15m", "5m", "1m"].index(s) if s in ["1d", "1h", "30m", "15m", "5m", "1m"] else 99)
    strategies = [dict(name=s.name, horizon=s.horizon, intervals=list(s.intervals), description=s.description,
                       defaults=s.defaults, grid=s.grid, n_params=len(s.param_sets())) for s in REGISTRY.values()]
    return clean(dict(intervals=intervals, strategies=strategies, best=best_params()))


@app.post("/api/backtest")
def backtest(spec: RunSpec):
    try:
        st = get(spec.strategy)
    except KeyError as e:
        raise HTTPException(404, str(e))
    df = dataset(spec.interval, spec.refresh)
    cfg = cfg_of(spec)
    res = research.backtest(st, df, spec.params, cfg)
    bh = research.backtest(get("buy_hold"), df, {}, cfg.with_params(dict(dilution_lockout_days=None, dilution_exit=False)))
    i0 = 0
    if spec.start:  # replay window: indicators/positions still come from the full history
        ts = pd.Timestamp(spec.start)
        ts = ts.tz_localize(df.index.tz) if df.index.tz is not None else ts
        i0 = int(min(np.searchsorted(df.index, ts), len(df) - 2))
    view = df.iloc[i0:]
    base = res.equity.iloc[i0 - 1] if i0 else cfg.initial_cash
    bbase = bh.equity.iloc[i0 - 1] if i0 else cfg.initial_cash
    eq, beq = res.equity.iloc[i0:] / base, bh.equity.iloc[i0:] / bbase
    tr = res.trades[res.trades.exit_time >= view.index[0]].copy() if len(res.trades) else res.trades.copy()
    btr = bh.trades[bh.trades.exit_time >= view.index[0]] if len(bh.trades) else bh.trades
    metrics = M.summarize(eq * cfg.initial_cash, tr, res.position.iloc[i0:])
    bh_metrics = M.summarize(beq * cfg.initial_cash, btr, bh.position.iloc[i0:])
    if len(tr):
        tr["entry_t"] = epoch(pd.DatetimeIndex(tr.entry_time))
        tr["exit_t"] = epoch(pd.DatetimeIndex(tr.exit_time))
        tr["entry_time"] = tr.entry_time.astype(str)
        tr["exit_time"] = tr.exit_time.astype(str)
    t0 = epoch(view.index[:1])[0]
    return clean(dict(
        strategy=st.name, interval=spec.interval, params={**st.defaults, **spec.params},
        time=epoch(view.index),
        ohlc=view[["open", "high", "low", "close"]].round(4).values.tolist(),
        volume=view["volume"].tolist(),
        equity=eq.round(6).tolist(),
        bh=beq.round(6).tolist(),
        position=np.sign(res.position.iloc[i0:]).tolist(),
        stop=res.stop_level.iloc[i0:].round(4).tolist() if res.stop_level is not None else [],
        trades=tr.to_dict("records"),
        metrics=metrics,
        bh_metrics=bh_metrics,
        earnings=[x for x in _earnings_bars(df) if x >= t0],
        dilution=[x for x in _dilution_bars(df) if x >= t0],
    ))


def _earnings_bars(df: pd.DataFrame) -> list[int]:
    """First bar of each earnings reaction session."""
    if "days_to_earnings" not in df:
        return []
    hit = df.index[df["days_to_earnings"].to_numpy() == 0]
    if not len(hit):
        return []
    days = (hit.tz_localize(None) if hit.tz is not None else hit).normalize()
    first = pd.Series(hit, index=days).groupby(level=0).first()
    return epoch(pd.DatetimeIndex(list(first)))


def _dilution_bars(df: pd.DataFrame) -> list[int]:
    """First bar that trades on each dilution filing (reaction session)."""
    if "days_since_dilution" not in df:
        return []
    d = df["days_since_dilution"]
    hit = df.index[(d == 0) & (d.shift(1) != 0)]
    return epoch(pd.DatetimeIndex(hit)) if len(hit) else []


# ---------------------------------------------------------------- jobs (SSE)

class Job:
    def __init__(self, spec: RunSpec):
        self.id = uuid.uuid4().hex[:8]
        self.spec = spec
        self.events: list[dict] = []
        self.done = False

    def emit(self, e: dict):
        self.events.append(clean({**e, "ts": time.time()}))

    def run(self):
        spec = self.spec
        try:
            df = dataset(spec.interval, spec.refresh)
            cfg = cfg_of(spec)
            if spec.kind == "leaderboard":
                strategies = [get(n) for n in spec.only] if spec.only else for_interval(spec.interval)
                if REGISTRY["buy_hold"] not in strategies:
                    strategies.append(REGISTRY["buy_hold"])
                lb, wfs = research.leaderboard(df, spec.interval, cfg, strategies, progress=self.emit)
                if not spec.only:
                    research.write_report(spec.interval, lb, wfs, df, cfg)
                self.emit(dict(type="done", leaderboard=lb.to_dict("records")))
            else:
                st = get(spec.strategy)
                kw = research.WF_DEFAULTS.get(spec.interval, {})
                wf = research.walk_forward(st, df, cfg, progress=self.emit, **kw)
                tr = wf.oos_trades.copy()
                for c in ("entry_time", "exit_time"):
                    if c in tr:
                        tr[c] = tr[c].astype(str)
                self.emit(dict(type="done", metrics=wf.metrics, last_params=wf.last_params,
                               trades=tr.to_dict("records")))
        except Exception as exc:
            self.emit(dict(type="error", message=f"{type(exc).__name__}: {exc}"))
        finally:
            self.done = True


JOBS: dict[str, Job] = {}


@app.post("/api/jobs")
def start_job(spec: RunSpec):
    if spec.kind == "walkforward" and spec.strategy not in REGISTRY:
        raise HTTPException(404, f"unknown strategy {spec.strategy}")
    job = Job(spec)
    JOBS[job.id] = job
    threading.Thread(target=job.run, daemon=True).start()
    return {"id": job.id}


@app.get("/api/jobs/{job_id}/stream")
def stream(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "no such job")

    def gen():
        i, last_beat = 0, time.time()
        while True:
            while i < len(job.events):
                yield f"data: {json.dumps(job.events[i])}\n\n"
                i += 1
            if job.done and i >= len(job.events):
                return
            if time.time() - last_beat > 10:
                yield ": keepalive\n\n"
                last_beat = time.time()
            time.sleep(0.1)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/journal")
def journal():
    path = PAPER_DIR / "journal.csv"
    if not path.exists():
        return []
    return clean(pd.read_csv(path).tail(500).iloc[::-1].to_dict("records"))


@app.get("/api/leaderboard/{interval}")
def saved_leaderboard(interval: str):
    path = REPORTS_DIR / interval / "leaderboard.csv"
    if not path.exists():
        return []
    return clean(pd.read_csv(path).to_dict("records"))


def _port_free(host: str, port: int) -> bool:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def _is_dashboard(host: str, port: int) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/meta", timeout=2) as r:
            return r.status == 200 and b"strategies" in r.read()
    except Exception:
        return False


def serve(host: str = "127.0.0.1", port: int = 8050, open_browser: bool = True):
    import uvicorn
    import webbrowser

    if not _port_free(host, port):
        if _is_dashboard(host, port):
            print(f"QBTS Lab is already running on http://{host}:{port} - opening it.")
            if open_browser:
                webbrowser.open(f"http://{host}:{port}")
            return
        busy = port
        while not _port_free(host, port) and port < busy + 20:
            port += 1
        print(f"Port {busy} is used by another program; using {port} instead.")
    url = f"http://{host}:{port}"
    print(f"QBTS Lab on {url}  (Ctrl+C to stop)")
    if open_browser:
        t = threading.Timer(1.2, lambda: webbrowser.open(url))
        t.daemon = True
        t.start()
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except KeyboardInterrupt:
        pass
