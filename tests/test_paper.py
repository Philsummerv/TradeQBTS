import numpy as np
import pandas as pd

from qbts.paper import broker as B, runner as R
from qbts.strategies.base import REGISTRY, Strategy, frame
from tests.test_core import synth


def test_runner_enters_on_fresh_signal_and_exits(tmp_path, monkeypatch):
    monkeypatch.setattr(B, "PAPER_DIR", tmp_path)
    monkeypatch.setattr(R, "PAPER_DIR", tmp_path)
    df = synth(60)
    df.index = pd.bdate_range("2025-01-02", periods=60)
    monkeypatch.setattr(R, "build_dataset", lambda interval, refresh=True: df)
    monkeypatch.setattr(R, "load_filings", lambda sym: pd.DataFrame(columns=["accepted", "kind"]))
    state = {"t": 1}

    def fn(d, **_):
        t = np.full(len(d), np.nan)
        t[-1] = state["t"]
        return frame(d.index, t, stop=d["close"] * 0.9)

    REGISTRY["_test"] = Strategy("_test", fn, {}, {}, "swing", engine={"earnings_flat_days": None})
    try:
        br = B.SimBroker("t", 10_000, 0)
        row = R.run_once("_test", "1d", {}, br)
        assert row["action"] == "enter_long" and br.position("QBTS") > 0
        assert np.isclose(br.state["stops"]["QBTS"]["stop"], df.close.iloc[-1] * 0.9)
        state["t"] = 0
        R.run_once("_test", "1d", {}, br)  # model has a pending exit on the last bar
        assert br.position("QBTS") == 0
        assert len(pd.read_csv(tmp_path / "journal.csv")) == 2
    finally:
        REGISTRY.pop("_test")


def test_drop_incomplete_bar():
    idx = pd.date_range("2026-10-16 09:30", periods=4, freq="5min", tz="America/New_York")
    df = pd.DataFrame({"close": 1.0}, index=idx)
    now = pd.Timestamp("2026-10-16 09:47", tz="America/New_York")
    assert R.drop_incomplete_bar(df, "5m", now).index[-1] == idx[2]
