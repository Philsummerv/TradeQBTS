import numpy as np
import pandas as pd
import pytest

from qbts import features as F
from qbts.engine import EngineConfig, run
from qbts.research import walk_forward
from qbts.strategies import REGISTRY, get
from qbts.strategies.base import events


def synth(n=600, seed=1, freq="B", tz=None):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-02", periods=n, freq=freq, tz=tz)
    c = 10 * np.exp(np.cumsum(rng.normal(0, 0.04, n)))
    o = c * np.exp(rng.normal(0, 0.01, n))
    h = np.maximum(o, c) * (1 + rng.uniform(0, 0.03, n))
    l = np.minimum(o, c) * (1 - rng.uniform(0, 0.03, n))
    df = pd.DataFrame(dict(open=o, high=h, low=l, close=c, volume=rng.uniform(1e6, 5e6, n)), index=idx)
    df["ionq_close"] = c * np.exp(rng.normal(0, 0.02, n))
    df["rgti_close"] = c * np.exp(rng.normal(0, 0.02, n))
    df["vix"] = 18.0
    return df


def intraday_synth(days=40, bar=5):
    sessions = pd.bdate_range("2026-01-05", periods=days)
    idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30 + k * bar) for d in sessions for k in range(390 // bar)]).tz_localize("America/New_York")
    df = synth(len(idx), seed=3)
    df.index = idx
    return df


FEATURES = {
    "rsi": lambda d: F.rsi(d["close"], 14),
    "atr": lambda d: F.atr(d),
    "z": lambda d: F.bollinger(d["close"])[0],
    "rvol": lambda d: F.rvol(d["volume"]),
    "obv_slope": lambda d: F.rolling_slope(F.obv(d), 10),
    "avwap": lambda d: F.rolling_low_anchor_vwap(d, 100),
    "resid": lambda d: F.peer_residual(d),
}


@pytest.mark.parametrize("name", FEATURES)
def test_features_are_causal(name):
    df = synth(400)
    full = FEATURES[name](df)
    for k in (150, 260, 399):
        part = FEATURES[name](df.iloc[: k + 1])
        assert np.isclose(full.iloc[k], part.iloc[-1], equal_nan=True), (name, k)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_signals_are_causal(name):
    st = get(name)
    df = intraday_synth(15) if st.horizon == "intraday" else synth(400)
    full = st.signals(df)["target"]
    k = len(df) - 40
    part = st.signals(df.iloc[: k + 1])["target"]
    assert np.allclose(full.iloc[: k + 1].values, part.values, equal_nan=True)


def test_fill_next_open_with_slippage():
    df = synth(10)
    tgt = np.full(10, np.nan)
    tgt[2] = 1
    tgt[5] = 0
    r = run(df, pd.DataFrame({"target": tgt}, index=df.index),
            EngineConfig(slippage_bps=10, earnings_flat_days=None, integer_shares=False))
    t = r.trades.iloc[0]
    assert t.entry_time == df.index[3] and np.isclose(t.entry_px, df.open.iloc[3] * 1.001)
    assert t.exit_time == df.index[6] and np.isclose(t.exit_px, df.open.iloc[6] * 0.999)
    assert np.isclose(r.equity.iloc[-1], 100_000 * t.exit_px / t.entry_px)


def test_stop_gap_fills_at_open():
    idx = pd.bdate_range("2024-01-01", periods=5)
    df = pd.DataFrame(dict(open=[10, 10, 10, 8, 8], high=[10.5] * 3 + [8.2, 8.2], low=[9.8, 9.8, 9.8, 7.9, 7.9],
                           close=[10, 10, 10, 8, 8], volume=1e6), index=idx, dtype=float)
    sig = pd.DataFrame({"target": [1, np.nan, np.nan, np.nan, np.nan], "stop": [9.5] * 5}, index=idx)
    r = run(df, sig, EngineConfig(slippage_bps=0, earnings_flat_days=None))
    t = r.trades.iloc[0]
    assert t.reason == "stop" and t.exit_px == 8.0  # gapped through 9.5 -> filled at the 8.0 open


def test_earnings_flatten_and_block():
    df = synth(30)
    df["days_to_earnings"] = np.nan
    df.loc[df.index[10], "days_to_earnings"] = 1
    r = run(df, pd.DataFrame({"target": np.ones(30)}, index=df.index), EngineConfig(earnings_flat_days=1))
    first = r.trades.iloc[0]
    assert first.exit_time == df.index[10] and first.reason == "earnings"
    assert r.position.iloc[10] == 0 and r.position.iloc[11] == 0 and r.position.iloc[12] != 0


def test_eod_flat_intraday():
    df = intraday_synth(3)
    r = run(df, pd.DataFrame({"target": np.ones(len(df))}, index=df.index), EngineConfig(eod_flat=True, earnings_flat_days=None))
    assert (r.trades.reason == "eod").all()
    last = F.is_last_bar_of_session(df.index)
    assert (r.position[last] == 0).all()


def test_short_requires_permission():
    df = synth(20)
    sig = pd.DataFrame({"target": -np.ones(20)}, index=df.index)
    assert len(run(df, sig, EngineConfig(allow_short=False)).trades) == 0
    assert run(df, sig, EngineConfig(allow_short=True, earnings_flat_days=None)).position.iloc[-1] < 0


def test_events_long_exit_does_not_flatten_short():
    le = pd.Series([0, 0, 0, 0], dtype=bool)
    lx = pd.Series([0, 0, 1, 1], dtype=bool)
    se = pd.Series([0, 1, 0, 0], dtype=bool)
    sx = pd.Series([0, 0, 0, 1], dtype=bool)
    out = events(le, lx, se, sx)
    assert np.isnan(out[0]) and out[1] == -1 and np.isnan(out[2]) and out[3] == 0


def test_walk_forward_runs():
    wf = walk_forward(get("rsi2"), synth(700), EngineConfig(), train_days=250, test_days=100, min_trades=1)
    assert len(wf.folds) == 5
    assert wf.oos_equity.index.is_monotonic_increasing
