"""Project-wide constants and paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
PAPER_DIR = ROOT / "paper_state"

TICKER = "QBTS"
PEERS = ["IONQ", "RGTI", "QUBT"]
MACRO = ["QQQ", "IWM", "^VIX"]

# QBTS began trading on NYSE after the DPCM SPAC merger. Earlier rows are SPAC
# shell prices (~$10 trust value) and must never be used for research.
LISTING_DATE = "2022-08-08"

TZ = "America/New_York"

# yfinance history limits per interval (period string passed to the download).
YF_PERIODS = {
    "1d": "max",
    "1h": "730d",
    "30m": "60d",
    "15m": "60d",
    "5m": "60d",
    "1m": "7d",
}

INTRADAY = {"1m", "5m", "15m", "30m", "1h"}
