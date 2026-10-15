"""Data ingestion for the Market Risk Index (Student B).

Two sources, used for different jobs:

* The course-provided CoinMarketCap history (``data/raw/coinmarketcap``, 2014-2025)
  is the training and validation data: 11 years cover far more risk regimes than any
  free API window.
* Kraken's public OHLC API is what the deployed service reads. Its newest 720 daily
  candles give the out-of-source test period (2026) and the live inference data.
  Each candle is stamped with the start of its UTC day and the newest one is still in
  progress, so it is dropped: features are only ever built from closed days.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pandas as pd
import requests

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"

# Brief token -> Kraken pair code
KRAKEN_PAIRS: dict[str, str] = {
    "BTC": "XXBTZUSD",
    "ETH": "XETHZUSD",
    "XRP": "XXRPZUSD",
    "SOL": "SOLUSD",
    "DOGE": "XDGUSD",
    "XMR": "XXMRZUSD",
    "XLM": "XXLMZUSD",
    "TRX": "TRXUSD",
}
SUPPORTED_TOKENS: list[str] = list(KRAKEN_PAIRS)

OHLCV_COLUMNS = ["date", "token", "open", "high", "low", "close", "vwap", "volume", "trades"]


def fetch_kraken_daily(token: str, timeout: float = 20.0) -> pd.DataFrame:
    """Download the latest 720 daily candles for one token (incomplete day included)."""
    token = token.upper()
    if token not in KRAKEN_PAIRS:
        raise ValueError(f"Unsupported token '{token}'. Supported: {SUPPORTED_TOKENS}")

    resp = requests.get(
        KRAKEN_OHLC_URL,
        params={"pair": KRAKEN_PAIRS[token], "interval": 1440},
        headers={"User-Agent": "36120-AT3-Group06-StudentB/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()
    if payload.get("error"):
        raise RuntimeError(f"Kraken returned an error for {token}: {payload['error']}")

    # The result is keyed by Kraken's canonical pair name plus a "last" cursor
    candles = next(v for k, v in payload["result"].items() if k != "last")
    df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "vwap", "volume", "trades"])
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    for col in ["open", "high", "low", "close", "vwap", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trades"] = df["trades"].astype(int)
    df["token"] = token
    return df[OHLCV_COLUMNS].sort_values("date").reset_index(drop=True)


def drop_incomplete_candle(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Keep only candles whose UTC day has fully closed."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
    return df[df["date"] + pd.Timedelta(days=1) <= now].reset_index(drop=True)


def fetch_all_tokens(tokens: list[str] | None = None, pause: float = 1.0) -> pd.DataFrame:
    """Download closed daily candles for every token (Kraken allows ~1 public call/sec)."""
    frames = []
    for i, token in enumerate(tokens or SUPPORTED_TOKENS):
        if i:
            time.sleep(pause)
        frames.append(drop_incomplete_candle(fetch_kraken_daily(token)))
    return pd.concat(frames, ignore_index=True)


def load_or_fetch_snapshot(path: str | Path, refresh: bool = False) -> pd.DataFrame:
    """Load the committed raw snapshot, or pull a fresh one from Kraken and save it.

    Kraken only serves a rolling 720-day window, so the snapshot is what makes the
    experiment reproducible. Set ``refresh=True`` to rebuild it from the live API.
    """
    path = Path(path)
    if path.exists() and not refresh:
        return pd.read_csv(path, parse_dates=["date"])
    df = fetch_all_tokens()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def audit_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """One row per token summarising coverage and data-quality checks."""
    rows = []
    for token, g in df.groupby("token", sort=False):
        g = g.sort_values("date")
        step = g["date"].diff().dt.days.dropna()
        rows.append(
            {
                "token": token,
                "rows": len(g),
                "first_date": g["date"].min().date(),
                "last_date": g["date"].max().date(),
                "duplicate_dates": int(g["date"].duplicated().sum()),
                "missing_days": int((step - 1).clip(lower=0).sum()),
                "null_values": int(g[["open", "high", "low", "close", "volume"]].isna().sum().sum()),
                "non_positive_volume": int((g["volume"] <= 0).sum()),
                "high_below_low": int((g["high"] < g["low"]).sum()),
                "close_outside_range": int(((g["close"] > g["high"]) | (g["close"] < g["low"])).sum()),
            }
        )
    return pd.DataFrame(rows)


PROVIDED_COLUMNS = ["date", "token", "open", "high", "low", "close", "volume", "marketCap"]


def load_provided_dataset(root: str | Path) -> pd.DataFrame:
    """Read the CoinMarketCap yearly exports (one folder per token, ';'-separated, newest first).

    Empty yearly files (years before a token existed) are skipped. Consecutive yearly
    files overlap at their boundary dates; those duplicate rows are identical, so the
    last copy is kept.
    """
    frames = []
    for path in sorted(Path(root).glob("*/*.csv")):
        if path.stat().st_size < 200:  # header-only placeholder file
            continue
        df = pd.read_csv(path, sep=";", encoding="utf-8-sig")
        df["token"] = path.parent.name
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["timeOpen"], utc=True).dt.tz_localize(None).dt.normalize()
    raw = raw.sort_values(["token", "date"]).drop_duplicates(["token", "date"], keep="last")
    return raw[PROVIDED_COLUMNS].reset_index(drop=True)


def reindex_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Insert empty rows for missing calendar days so rolling windows never span a gap."""
    parts = []
    for token, g in df.groupby("token", sort=False):
        days = pd.DataFrame({"date": pd.date_range(g["date"].min(), g["date"].max(), freq="D"), "token": token})
        parts.append(days.merge(g, on=["date", "token"], how="left"))
    return pd.concat(parts, ignore_index=True)


def provided_file_inventory(root: str | Path) -> pd.DataFrame:
    """One row per yearly export file: token, file name, rows, and whether it is empty."""
    rows = []
    for path in sorted(Path(root).glob("*/*.csv")):
        n = 0 if path.stat().st_size < 200 else sum(1 for _ in path.open(encoding="utf-8-sig")) - 1
        year = re.search(r"_(\d{4})-", path.name)
        rows.append({"token": path.parent.name, "file": path.name, "start_year": int(year.group(1)) if year else None,
                     "rows": n, "is_empty": n == 0})
    return pd.DataFrame(rows)

