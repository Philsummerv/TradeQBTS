"""Market data download, caching and dataset assembly.

Every download is merged into a parquet cache instead of replacing it. yfinance
only serves 60 days of 5m/15m bars and 730 days of 1h bars, so running
`python -m qbts fetch` regularly (e.g. weekly) grows the intraday history
beyond what the API exposes at any single moment.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import DATA_DIR, INTRADAY, LISTING_DATE, MACRO, PEERS, TICKER, TZ, YF_PERIODS

log = logging.getLogger(__name__)

OHLCV = ["open", "high", "low", "close", "volume"]


def _safe(sym: str) -> str:
    return sym.replace("^", "_").replace("/", "_")


def cache_path(sym: str, interval: str):
    return DATA_DIR / interval / f"{_safe(sym)}.parquet"


def _normalize(raw: pd.DataFrame, interval: str) -> pd.DataFrame:
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[[c for c in OHLCV if c in df.columns]]
    idx = pd.DatetimeIndex(df.index)
    if interval in INTRADAY:
        idx = idx.tz_localize("UTC") if idx.tz is None else idx
        idx = idx.tz_convert(TZ)
    else:
        idx = (idx.tz_localize(None) if idx.tz is not None else idx).normalize()
    df.index = idx
    df.index.name = "time"
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df[~df.index.duplicated(keep="last")].sort_index().astype(float)


def download(sym: str, interval: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        sym,
        period=YF_PERIODS[interval],
        interval=interval,
        auto_adjust=True,
        prepost=False,
        progress=False,
        multi_level_index=False,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"no data returned for {sym} {interval}")
    return _normalize(raw, interval)


def fetch(sym: str, interval: str) -> pd.DataFrame:
    """Download and merge into the cache. Returns the merged frame."""
    new = download(sym, interval)
    path = cache_path(sym, interval)
    if path.exists():
        old = pd.read_parquet(path)
        merged = pd.concat([old, new])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = new
    path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_parquet(path)
    log.info("%s %s: %d rows (%s -> %s)", sym, interval, len(merged), merged.index[0], merged.index[-1])
    return merged


def load(sym: str, interval: str, refresh: bool = False) -> pd.DataFrame:
    path = cache_path(sym, interval)
    if refresh or not path.exists():
        return fetch(sym, interval)
    return pd.read_parquet(path)


# ---------------------------------------------------------------- earnings

def earnings_path(sym: str):
    return DATA_DIR / f"earnings_{_safe(sym)}.csv"


def fetch_earnings(sym: str = TICKER) -> pd.Series:
    """Store earnings timestamps; merged with any previously stored ones."""
    import yfinance as yf

    ed = yf.Ticker(sym).get_earnings_dates(limit=60)
    stamps = pd.DatetimeIndex(ed.index).tz_convert(TZ)
    new = pd.Series(stamps.strftime("%Y-%m-%d %H:%M"), name="timestamp")
    path = earnings_path(sym)
    if path.exists():
        new = pd.concat([pd.read_csv(path)["timestamp"], new])
    out = pd.Series(sorted(set(new)), name="timestamp")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_frame().to_csv(path, index=False)
    return out


def earnings_reaction_dates(sym: str = TICKER) -> pd.DatetimeIndex:
    """Date of the first regular session that can react to each report.

    Reports released before 09:30 ET react the same day; reports at/after the
    close react the next business day.
    """
    path = earnings_path(sym)
    if not path.exists():
        try:
            fetch_earnings(sym)
        except Exception as exc:  # network failures should not kill research
            log.warning("earnings fetch failed: %s", exc)
            return pd.DatetimeIndex([])
    ts = pd.to_datetime(pd.read_csv(path)["timestamp"])
    out = []
    for t in ts:
        d = t.normalize()
        if t.hour * 60 + t.minute >= 16 * 60:
            d = d + pd.offsets.BDay(1)
        out.append(d)
    return pd.DatetimeIndex(sorted(set(out)))


def add_earnings_columns(df: pd.DataFrame, reaction_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """days_to_earnings: business days until the next reaction day (0 = today).

    Known in advance from the calendar, so it is not lookahead. The engine
    uses it to flatten before the binary gap.
    """
    df = df.copy()
    dates = df.index.tz_localize(None).normalize() if df.index.tz is not None else df.index.normalize()
    d64 = dates.values.astype("datetime64[D]")
    if len(reaction_dates) == 0:
        df["days_to_earnings"] = np.nan
        df["days_since_earnings"] = np.nan
        return df
    r64 = np.asarray(reaction_dates.values.astype("datetime64[D]"))
    nxt = np.searchsorted(r64, d64, side="left")
    prv = np.searchsorted(r64, d64, side="right") - 1
    dte = np.full(len(df), np.nan)
    dse = np.full(len(df), np.nan)
    ok = nxt < len(r64)
    dte[ok] = np.busday_count(d64[ok], r64[nxt[ok]])
    ok = prv >= 0
    dse[ok] = np.busday_count(r64[prv[ok]], d64[ok])
    df["days_to_earnings"] = dte
    df["days_since_earnings"] = dse
    return df


# ---------------------------------------------------------------- dataset

def fetch_all(intervals=("1d", "1h", "15m", "5m"), symbols=None) -> None:
    symbols = symbols or [TICKER, *PEERS, *MACRO]
    for interval in intervals:
        for sym in symbols:
            if sym == "^VIX" and interval != "1d":
                continue  # daily VIX is enough for regime gating
            try:
                fetch(sym, interval)
            except Exception as exc:
                log.warning("fetch %s %s failed: %s", sym, interval, exc)
    fetch_earnings(TICKER)


def build_dataset(interval: str = "1d", refresh: bool = False, peers=PEERS) -> pd.DataFrame:
    """QBTS OHLCV plus peer closes, VIX and the earnings calendar on one index.

    Peer/VIX columns are forward-filled only (never back-filled). For
    intraday bars the VIX value is the *previous* day's close, since the
    current day's close is not known during the session.
    """
    df = load(TICKER, interval, refresh=refresh)
    df = df[df.index >= pd.Timestamp(LISTING_DATE, tz=df.index.tz)].copy()

    for p in [*peers, "QQQ", "IWM"]:
        try:
            pc = load(p, interval, refresh=refresh)["close"].rename(f"{p.lower()}_close")
            df = df.join(pc, how="left")
            df[pc.name] = df[pc.name].ffill()
        except Exception as exc:
            log.warning("peer %s unavailable: %s", p, exc)

    try:
        vix = load("^VIX", "1d", refresh=refresh)["close"]
        if interval in INTRADAY:
            vix = vix.shift(1)
            day = df.index.tz_localize(None).normalize()
            df["vix"] = vix.reindex(day, method="ffill").values
        else:
            df["vix"] = vix.reindex(df.index, method="ffill").values
    except Exception as exc:
        log.warning("VIX unavailable: %s", exc)
        df["vix"] = np.nan

    return add_earnings_columns(df, earnings_reaction_dates(TICKER))
