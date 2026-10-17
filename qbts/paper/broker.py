"""Broker adapters for paper trading.

SimBroker  - local JSON account; no signup needed. Good for dry runs.
AlpacaBroker - Alpaca paper-trading REST API (free). Put keys in .env:
    ALPACA_API_KEY_ID=...
    ALPACA_API_SECRET_KEY=...
"""
from __future__ import annotations

import json
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone

from ..config import PAPER_DIR


class Broker(ABC):
    @abstractmethod
    def equity(self) -> float: ...

    @abstractmethod
    def position(self, sym: str) -> float: ...

    @abstractmethod
    def market_order(self, sym: str, qty: float, price_hint: float, stop: float | None = None) -> dict: ...

    @abstractmethod
    def set_stop(self, sym: str, qty: float, stop: float | None) -> None:
        """Replace any working protective stop for `sym` (qty signed: >0 sells)."""

    def check_stops(self, sym: str, low: float, high: float) -> None:
        """Simulated brokers trigger stops here; real brokers do it themselves."""


class SimBroker(Broker):
    def __init__(self, name: str = "sim", cash: float = 100_000.0, slippage_bps: float = 10.0):
        self.path = PAPER_DIR / f"{name}_account.json"
        self.slip = slippage_bps / 1e4
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = dict(cash=cash, positions={}, stops={}, last_price={}, fills=[])
            self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2, default=str))

    def equity(self) -> float:
        return self.state["cash"] + sum(q * self.state["last_price"].get(s, 0.0) for s, q in self.state["positions"].items())

    def mark(self, sym: str, price: float):
        self.state["last_price"][sym] = price
        self._save()

    def position(self, sym: str) -> float:
        return self.state["positions"].get(sym, 0.0)

    def market_order(self, sym, qty, price_hint, stop=None):
        px = price_hint * (1 + self.slip * (1 if qty > 0 else -1))
        self.state["cash"] -= qty * px
        self.state["positions"][sym] = self.position(sym) + qty
        if abs(self.state["positions"][sym]) < 1e-9:
            self.state["positions"].pop(sym)
            self.state["stops"].pop(sym, None)
        fill = dict(time=datetime.now(timezone.utc).isoformat(), sym=sym, qty=qty, price=px)
        self.state["fills"].append(fill)
        self.state["last_price"][sym] = price_hint
        self._save()
        if stop is not None and sym in self.state["positions"]:
            self.set_stop(sym, self.state["positions"][sym], stop)
        return fill

    def set_stop(self, sym, qty, stop):
        if stop is None or qty == 0:
            self.state["stops"].pop(sym, None)
        else:
            self.state["stops"][sym] = dict(qty=qty, stop=stop)
        self._save()

    def check_stops(self, sym, low, high):
        st = self.state["stops"].get(sym)
        pos = self.position(sym)
        if not st or pos == 0:
            return
        if (pos > 0 and low <= st["stop"]) or (pos < 0 and high >= st["stop"]):
            self.market_order(sym, -pos, st["stop"])
            self.state["stops"].pop(sym, None)
            self._save()


class AlpacaBroker(Broker):
    def __init__(self, base_url: str = "https://paper-api.alpaca.markets"):
        import requests
        from dotenv import load_dotenv

        load_dotenv()
        key, secret = os.getenv("ALPACA_API_KEY_ID"), os.getenv("ALPACA_API_SECRET_KEY")
        if not key or not secret:
            raise RuntimeError("set ALPACA_API_KEY_ID / ALPACA_API_SECRET_KEY in .env")
        if "paper" not in base_url:
            raise RuntimeError("refusing to run against a non-paper Alpaca endpoint")
        self.base = base_url.rstrip("/")
        self.s = requests.Session()
        self.s.headers.update({"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret})

    def _req(self, method, path, **kw):
        r = self.s.request(method, f"{self.base}{path}", timeout=20, **kw)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json() if r.content else {}

    def equity(self):
        return float(self._req("GET", "/v2/account")["equity"])

    def position(self, sym):
        p = self._req("GET", f"/v2/positions/{sym}")
        return float(p["qty"]) if p else 0.0

    def _cancel_open(self, sym):
        for o in self._req("GET", "/v2/orders", params={"status": "open", "symbols": sym}) or []:
            self._req("DELETE", f"/v2/orders/{o['id']}")

    def market_order(self, sym, qty, price_hint, stop=None):
        self._cancel_open(sym)  # stops would otherwise block the reversal
        body = dict(symbol=sym, qty=str(abs(int(qty))), side="buy" if qty > 0 else "sell",
                    type="market", time_in_force="day")
        if stop is not None:  # one-triggers-other: protective stop goes live on fill
            body.update(order_class="oto", stop_loss=dict(stop_price=f"{stop:.2f}"))
        return self._req("POST", "/v2/orders", json=body)

    def set_stop(self, sym, qty, stop):
        for o in self._req("GET", "/v2/orders", params={"status": "open", "symbols": sym}) or []:
            if o.get("type") == "stop":
                self._req("DELETE", f"/v2/orders/{o['id']}")
        if stop is None or qty == 0:
            return
        self._req("POST", "/v2/orders", json=dict(
            symbol=sym, qty=str(abs(int(qty))), side="sell" if qty > 0 else "buy",
            type="stop", stop_price=f"{stop:.2f}", time_in_force="gtc"))
