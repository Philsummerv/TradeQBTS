import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from qbts.dashboard import server  # noqa: E402
from tests.test_core import synth  # noqa: E402


@pytest.fixture
def client(monkeypatch):
    df = synth(400)
    monkeypatch.setattr(server, "dataset", lambda interval, refresh=False: df)
    return TestClient(server.app)


def test_backtest_payload(client):
    r = client.post("/api/backtest", json={"strategy": "rsi2", "interval": "1d"})
    assert r.status_code == 200
    d = r.json()
    n = len(d["time"])
    assert n == 400 and len(d["equity"]) == n and len(d["ohlc"]) == n and len(d["stop"]) == n
    assert d["time"] == sorted(d["time"])


def test_walkforward_job_streams_folds(client):
    jid = client.post("/api/jobs", json={"kind": "walkforward", "strategy": "rsi2", "interval": "1d"}).json()["id"]
    with client.stream("GET", f"/api/jobs/{jid}/stream") as s:
        events = [json.loads(line[6:]) for line in s.iter_lines() if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "wf_start" and types[-1] == "done" and "fold" in types


def test_backtest_replay_window_matches_full_run(client):
    full = client.post("/api/backtest", json={"strategy": "rsi2", "interval": "1d"}).json()
    k = 300
    start = str(server.dataset("1d").index[k].date())
    win = client.post("/api/backtest", json={"strategy": "rsi2", "interval": "1d", "start": start}).json()
    assert win["time"] == full["time"][k:]
    scale = full["equity"][k - 1]
    assert all(abs(a * scale - b) < 1e-4 for a, b in zip(win["equity"], full["equity"][k:]))  # same path, rebased
    assert all(t["exit_t"] >= win["time"][0] for t in win["trades"])
