"""Market data download, caching and dataset assembly.

Every download is merged into a parquet cache instead of replacing it. yfinance
only serves 60 days of 5m/15m bars and 730 days of 1h bars, so running
`python -m qbts fetch` regularly (e.g. weekly) grows the intraday history
beyond what the API exposes at any single moment.
"""
from __future__ import annotations

import logging
import time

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


def download(sym: str, interval: str, retries: int = 3, backoff: float = 20.0) -> pd.DataFrame:
    """yfinance often returns nothing for a minute or so after the PC wakes from
    sleep (no network yet), so empty results are retried with a growing pause."""
    import yfinance as yf

    for attempt in range(retries):
        raw = yf.download(
            sym,
            period=YF_PERIODS[interval],
            interval=interval,
            auto_adjust=True,
            prepost=False,
            progress=False,
            multi_level_index=False,
            timeout=30,
        )
        if raw is not None and not raw.empty:
            return _normalize(raw, interval)
        if attempt < retries - 1:
            log.warning("no data for %s %s, retrying in %.0fs", sym, interval, backoff * (attempt + 1))
            time.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"no data returned for {sym} {interval}")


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


# ---------------------------------------------------------------- SEC filings (dilution)

# Which EDGAR forms count as new share supply.
#   offering : a takedown is happening now (ATM program, priced deal, selling holders)
#   shelf    : a new registration that makes future offerings possible
#   resale   : 424B3 supplements; QBTS staples one to nearly every 8-K/10-Q for its
#              old resale shelf, so they are noise and excluded by default
DILUTION_FORMS = {
    "offering": {"424B1", "424B2", "424B4", "424B5", "424B7", "S-3MEF", "S-1MEF"},
    "shelf": {"S-3", "S-3ASR", "S-1", "F-3", "F-3ASR", "F-1"},
    "resale": {"424B3"},
}
DEFAULT_DILUTION_KINDS = ("offering", "shelf")


def filings_path(sym: str):
    return DATA_DIR / f"filings_{_safe(sym)}.csv"


def _sec_get(url: str) -> dict:
    import os

    import requests
    from dotenv import load_dotenv

    load_dotenv()
    ua = os.getenv("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError("set SEC_USER_AGENT in .env (EDGAR requires a contact, e.g. 'TradeQBTS you@example.com')")
    r = requests.get(url, headers={"User-Agent": ua}, timeout=30)
    r.raise_for_status()
    return r.json()


def _cik(sym: str) -> int:
    for v in _sec_get("https://www.sec.gov/files/company_tickers.json").values():
        if v["ticker"].upper() == sym.upper():
            return int(v["cik_str"])
    raise KeyError(f"{sym} not found in SEC ticker list")


def fetch_filings(sym: str = TICKER) -> pd.DataFrame:
    """Every EDGAR filing for `sym` (all pages) -> data/filings_<sym>.csv.

    `accepted` is EDGAR's acceptance timestamp in ET: the moment the filing
    became public, which is what the backtest is allowed to know.
    """
    cik = _cik(sym)
    sub = _sec_get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    pages = [sub["filings"]["recent"]]
    for f in sub["filings"].get("files", []):
        pages.append(_sec_get(f"https://data.sec.gov/submissions/{f['name']}"))
    rows = pd.concat([pd.DataFrame({k: p[k] for k in ("form", "filingDate", "acceptanceDateTime", "accessionNumber")})
                      for p in pages], ignore_index=True)
    acc = pd.to_datetime(rows["acceptanceDateTime"], utc=True).dt.tz_convert(TZ)
    kind = {f: k for k, forms in DILUTION_FORMS.items() for f in forms}
    out = pd.DataFrame(dict(
        form=rows["form"], filing_date=rows["filingDate"], accepted=acc.dt.strftime("%Y-%m-%d %H:%M:%S"),
        accession=rows["accessionNumber"], kind=rows["form"].map(kind).fillna(""),
    )).drop_duplicates("accession").sort_values("accepted")
    path = filings_path(sym)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def load_filings(sym: str = TICKER, refresh: bool = False) -> pd.DataFrame:
    path = filings_path(sym)
    if refresh or not path.exists():
        try:
            return fetch_filings(sym)
        except Exception as exc:  # network / missing UA should not kill research
            log.warning("SEC filings fetch failed: %s", exc)
            if not path.exists():
                return pd.DataFrame(columns=["form", "filing_date", "accepted", "accession", "kind"])
    return pd.read_csv(path)


def dilution_times(filings: pd.DataFrame, kinds=DEFAULT_DILUTION_KINDS) -> pd.DatetimeIndex:
    """Acceptance times (tz-aware ET) of the filings that count as dilution."""
    f = filings[filings["kind"].isin(kinds)]
    return pd.DatetimeIndex(pd.to_datetime(f["accepted"])).tz_localize(TZ).sort_values()


def bar_times(index: pd.DatetimeIndex, interval: str) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(start, end) of every bar as tz-aware ET timestamps. Daily bars are the 09:30-16:00 session."""
    if interval in INTRADAY:
        start = index if index.tz is not None else index.tz_localize(TZ)
        end = start + pd.Timedelta(interval.replace("m", "min") if interval.endswith("m") else interval)
        day_close = start.normalize() + pd.Timedelta(hours=16)
        end = end.where(end <= day_close, day_close)
    else:
        day = (index.tz_localize(None) if index.tz is not None else index).normalize().tz_localize(TZ)
        start, end = day + pd.Timedelta(hours=9, minutes=30), day + pd.Timedelta(hours=16)
    return pd.DatetimeIndex(start), pd.DatetimeIndex(end)


def add_dilution_columns(df: pd.DataFrame, times: pd.DatetimeIndex, interval: str) -> pd.DataFrame:
    """Per-bar dilution state, using only filings public by the bar's close.

    days_since_dilution : sessions since the reaction day of the latest filing
                          known at this bar's close (0 = reaction day). The reaction
                          day is the filing's date, or the next business day if it was
                          accepted at/after 16:00 ET.
    dilution_at_open    : a filing became public since the previous bar started,
                          so a holder could act on it at this bar's open.
    """
    df = df.copy()
    n = len(df)
    df["days_since_dilution"] = np.nan
    df["dilution_at_open"] = False
    if n == 0 or len(times) == 0:
        return df
    start, end = bar_times(df.index, interval)
    t64 = times.tz_convert("UTC").tz_localize(None).values
    end64 = end.tz_convert("UTC").tz_localize(None).values
    start64 = start.tz_convert("UTC").tz_localize(None).values
    local = times.tz_localize(None)
    react = local.normalize()
    after = (local.hour * 60 + local.minute) >= 16 * 60
    react = pd.DatetimeIndex(np.where(after, react + pd.offsets.BDay(1), react))
    react = pd.DatetimeIndex(np.where(react.dayofweek >= 5, react + pd.offsets.BDay(0), react))  # weekend -> Monday
    last = np.searchsorted(t64, end64, side="right") - 1  # latest filing accepted <= bar close
    bar_day = start.tz_localize(None).normalize().values.astype("datetime64[D]")
    ok = last >= 0
    dsd = np.full(n, np.nan)
    dsd[ok] = np.busday_count(react.values.astype("datetime64[D]")[last[ok]], bar_day[ok])
    df["days_since_dilution"] = np.where(dsd >= 0, dsd, np.nan)  # filing known but reaction day not yet reached
    prev_start = np.concatenate([[start64[0] - np.timedelta64(7, "D")], start64[:-1]])
    known_now = np.searchsorted(t64, start64, side="right")
    known_prev = np.searchsorted(t64, prev_start, side="right")
    df["dilution_at_open"] = known_now > known_prev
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
    load_filings(TICKER, refresh=True)


def build_dataset(interval: str = "1d", refresh: bool = False, peers=PEERS,
                  dilution_kinds=DEFAULT_DILUTION_KINDS) -> pd.DataFrame:
    """QBTS OHLCV plus peer closes, VIX, the earnings calendar and SEC dilution
    filings on one index.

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

    df = add_earnings_columns(df, earnings_reaction_dates(TICKER))
    return add_dilution_columns(df, dilution_times(load_filings(TICKER, refresh=refresh), dilution_kinds), interval)
