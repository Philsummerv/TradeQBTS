import numpy as np
import pandas as pd

from qbts import data
from qbts.engine import EngineConfig, run
from qbts.paper import broker as B, runner as R
from qbts.strategies.base import REGISTRY, Strategy, frame
from tests.test_core import synth

TZ = "America/New_York"


def filings(*accepted, form="424B5"):
    return pd.DataFrame(dict(form=form, filing_date="", accepted=list(accepted), accession=[str(i) for i in range(len(accepted))],
                             kind="offering"))


def daily(n=30):
    df = synth(n)
    df.index = pd.bdate_range("2025-06-02", periods=n)
    return df


def test_daily_after_close_filing_reacts_next_session():
    df = data.add_dilution_columns(daily(), data.dilution_times(filings("2025-06-10 20:39:00")), "1d")
    d = df["days_since_dilution"]
    assert np.isnan(d.loc["2025-06-10"])           # not public at the 06-10 close
    assert d.loc["2025-06-11"] == 0 and d.loc["2025-06-13"] == 2
    assert df["dilution_at_open"].loc["2025-06-11"] and df["dilution_at_open"].sum() == 1


def test_daily_intraday_filing_known_at_that_close():
    df = data.add_dilution_columns(daily(), data.dilution_times(filings("2025-06-10 13:00:58")), "1d")
    assert df["days_since_dilution"].loc["2025-06-10"] == 0
    assert df["dilution_at_open"].loc["2025-06-11"] and not df["dilution_at_open"].loc["2025-06-10"]


def test_weekend_filing_reacts_monday():
    df = data.add_dilution_columns(daily(), data.dilution_times(filings("2025-06-07 11:00:00")), "1d")
    assert np.isnan(df["days_since_dilution"].loc["2025-06-06"])
    assert df["days_since_dilution"].loc["2025-06-09"] == 0 and df["dilution_at_open"].loc["2025-06-09"]


def test_hourly_bars_only_know_the_filing_after_it_lands():
    idx = pd.DatetimeIndex([pd.Timestamp("2025-06-10 09:30") + pd.Timedelta(hours=h) for h in range(7)]).tz_localize(TZ)
    df = synth(7)
    df.index = idx
    out = data.add_dilution_columns(df, data.dilution_times(filings("2025-06-10 13:00:58")), "1h")
    d = out["days_since_dilution"]
    assert d.loc[:"2025-06-10 11:30"].isna().all()   # 11:30 bar closes 12:30, before the filing
    assert (d.loc["2025-06-10 12:30":] == 0).all()   # 12:30 bar closes 13:30, after it
    assert out["dilution_at_open"].sum() == 1 and out["dilution_at_open"].loc["2025-06-10 13:30"]


def test_dilution_columns_are_causal():
    df = daily(60)
    t = data.dilution_times(filings("2025-06-10 20:39:00", "2025-07-01 12:00:00", "2025-08-01 08:00:00"))
    full = data.add_dilution_columns(df, t, "1d")
    for k in (5, 20, 35, 59):
        part = data.add_dilution_columns(df.iloc[: k + 1], t, "1d")
        assert np.isclose(full["days_since_dilution"].iloc[k], part["days_since_dilution"].iloc[-1], equal_nan=True)
        assert full["dilution_at_open"].iloc[k] == part["dilution_at_open"].iloc[-1]


def test_resale_supplements_excluded_by_default():
    f = pd.concat([filings("2025-06-10 20:39:00"), filings("2025-06-12 20:00:00").assign(form="424B3", kind="resale")])
    assert len(data.dilution_times(f)) == 1 and len(data.dilution_times(f, ("offering", "resale"))) == 2


def _with_filing(df, accepted):
    return data.add_dilution_columns(df, data.dilution_times(filings(accepted)), "1d")


def test_lockout_blocks_new_longs():
    df = _with_filing(daily(), "2025-06-10 20:39:00")
    sig = pd.DataFrame({"target": np.nan}, index=df.index)
    sig.loc["2025-06-12", "target"] = 1  # reaction day was 06-11, so 06-12 is session 1
    base = run(df, sig, EngineConfig(earnings_flat_days=None))
    assert base.trades.entry_time.iloc[0] == pd.Timestamp("2025-06-13")
    locked = run(df, sig, EngineConfig(earnings_flat_days=None, dilution_lockout_days=5))
    assert locked.trades.empty
    short = run(df, sig, EngineConfig(earnings_flat_days=None, dilution_lockout_days=2))
    assert short.trades.empty  # signal is only on 06-12; lockout covers it, no retry later


def test_dilution_exit_sells_at_the_gap_open():
    df = _with_filing(daily(), "2025-06-10 20:39:00")
    sig = pd.DataFrame({"target": np.nan}, index=df.index)
    sig.loc["2025-06-03", "target"] = 1
    res = run(df, sig, EngineConfig(earnings_flat_days=None, slippage_bps=0, dilution_exit=True))
    t = res.trades.iloc[0]
    assert t.reason == "dilution" and t.exit_time == pd.Timestamp("2025-06-11")
    assert np.isclose(t.exit_px, df.open.loc["2025-06-11"])
    held = run(df, sig, EngineConfig(earnings_flat_days=None, slippage_bps=0))
    assert held.trades.iloc[0].reason == "open"


def test_dilution_exit_cancels_buy_scheduled_for_the_gap_open():
    df = _with_filing(daily(), "2025-06-10 20:39:00")
    sig = pd.DataFrame({"target": np.nan}, index=df.index)
    sig.loc["2025-06-10", "target"] = 1  # would fill at the 06-11 open, right after the filing
    res = run(df, sig, EngineConfig(earnings_flat_days=None, dilution_exit=True))
    assert res.trades.empty


def test_runner_exits_on_filing_after_last_bar(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(R, "PAPER_DIR", tmp_path)
    df = daily(20)  # last bar 2025-06-27
    monkeypatch.setattr(R, "build_dataset", lambda interval, refresh=True: df)
    f = {"v": filings("2024-01-01 12:00:00")}
    monkeypatch.setattr(R, "load_filings", lambda sym: f["v"])
    monkeypatch.setattr(R, "now_et", lambda: pd.Timestamp("2025-06-27 21:00", tz=TZ))

    def fn(d, **_):
        t = np.full(len(d), np.nan)
        t[-1] = 1
        return frame(d.index, t)

    REGISTRY["_dil"] = Strategy("_dil", fn, {}, {}, "swing", engine={"earnings_flat_days": None})
    try:
        cfg = EngineConfig(dilution_exit=True)
        br = B.SimBroker("t", 10_000, 0)
        assert R.run_once("_dil", "1d", {}, br, cfg)["action"] == "enter_long"
        f["v"] = filings("2025-06-27 20:39:00")  # lands after the close of the last bar
        row = R.run_once("_dil", "1d", {}, br, cfg, join_existing=True)
        assert row["action"] == "dilution_exit" and br.position("QBTS") == 0
    finally:
        REGISTRY.pop("_dil")


def test_open_target_fills_at_that_bars_open():
    df = daily()
    sig = pd.DataFrame({"target": np.nan, "open_target": np.nan}, index=df.index)
    sig.loc["2025-06-11", "open_target"] = -1
    sig.loc["2025-06-13", "target"] = 0
    res = run(df, sig, EngineConfig(earnings_flat_days=None, slippage_bps=0, allow_short=True))
    t = res.trades.iloc[0]
    assert t.side == -1 and t.entry_time == pd.Timestamp("2025-06-11") and np.isclose(t.entry_px, df.open.loc["2025-06-11"])
    assert t.exit_time == pd.Timestamp("2025-06-16")
    assert run(df, sig, EngineConfig(earnings_flat_days=None)).trades.empty  # shorts not allowed


def _offering_df(interval="1d"):
    if interval == "1d":
        df = synth(120)
        df.index = pd.bdate_range("2025-03-03", periods=120)
    else:
        sessions = pd.bdate_range("2025-05-01", periods=60)
        idx = pd.DatetimeIndex([d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=h) for d in sessions for h in range(7)]).tz_localize(TZ)
        df = synth(len(idx), seed=4)
        df.index = idx
    t = data.dilution_times(filings("2025-06-10 20:39:00", "2025-07-08 12:10:00"))
    return data.add_dilution_columns(df, t, interval)


def test_short_offering_open_target_ignores_the_bar_it_trades():
    from qbts.strategies import get

    st = get("short_offering")
    for interval in ("1d", "1h"):
        df = _offering_df(interval)
        for regime in ("none", "below_sma", "no_run"):
            base = st.signals(df, regime=regime)
            for i in np.flatnonzero(df["dilution_at_open"].to_numpy()):
                bumped = df.copy()
                for col in ("close", "high", "low"):
                    bumped.iloc[i, bumped.columns.get_loc(col)] *= 3
                s2 = st.signals(bumped, regime=regime)
                assert np.array_equal(base["open_target"].iloc[: i + 1], s2["open_target"].iloc[: i + 1], equal_nan=True)
                assert np.allclose(base["stop"].iloc[: i + 1], s2["stop"].iloc[: i + 1], equal_nan=True)


def test_short_offering_trades_each_filing_and_covers():
    from qbts.research import backtest
    from qbts.strategies import get

    df = _offering_df("1d")
    tr = backtest(get("short_offering"), df, dict(hold_days=5, stop_pct=None), EngineConfig(earnings_flat_days=None)).trades
    assert list(tr.side) == [-1, -1]
    assert list(tr.entry_time) == [pd.Timestamp("2025-06-11"), pd.Timestamp("2025-07-09")]
    assert list(tr.bars) == [6, 5]  # hold counts from the reaction day; the 2nd filing reacted the day before entry


def test_runner_queues_short_for_next_open(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(R, "PAPER_DIR", tmp_path)
    df = daily(40)
    df = data.add_dilution_columns(df, data.dilution_times(filings("2024-01-01 12:00:00")), "1d")
    last = df.index[-1]
    monkeypatch.setattr(R, "build_dataset", lambda interval, refresh=True: df)
    monkeypatch.setattr(R, "load_filings", lambda sym: filings(f"{last.date()} 20:39:00"))
    monkeypatch.setattr(R, "earnings_reaction_dates", lambda sym: pd.DatetimeIndex([]))
    monkeypatch.setattr(R, "now_et", lambda: pd.Timestamp(f"{last.date()} 21:00", tz=TZ))
    br = B.SimBroker("t", 10_000, 0)
    row = R.run_once("short_offering", "1d", {}, br, EngineConfig(allow_short=True))
    assert row["action"] == "enter_short" and br.position("QBTS") < 0
    assert np.isclose(br.state["stops"]["QBTS"]["stop"], df.close.iloc[-1] * 1.25)
