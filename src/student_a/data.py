"""Kraken daily OHLCV ingestion and data auditing for Student A (Asset Performance Analytics).

Group 06 · UTS 36120 Advanced Machine Learning Applications (Spring 2026).
Student Name: Aryan Goel (26040826)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

logger = logging.getLogger(__name__)

KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"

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


def fetch_kraken_daily(token: str, timeout: float = 25.0) -> pd.DataFrame:
    """Download the latest 720 daily candles for a single token via Kraken public REST API."""
    token = token.upper()
    if token not in KRAKEN_PAIRS:
        raise ValueError(f"Unsupported token '{token}'. Supported tokens: {SUPPORTED_TOKENS}")

    pair = KRAKEN_PAIRS[token]
    resp = requests.get(
        KRAKEN_OHLC_URL,
        params={"pair": pair, "interval": 1440},
        headers={"User-Agent": "36120-AT3-Group06-StudentA/1.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    payload = resp.json()

    if payload.get("error"):
        raise RuntimeError(f"Kraken API error for {token}: {payload['error']}")

    candles = next(v for k, v in payload["result"].items() if k != "last")
    df = pd.DataFrame(candles, columns=["time", "open", "high", "low", "close", "vwap", "volume", "trades"])
    df["date"] = pd.to_datetime(df["time"], unit="s", utc=True).dt.tz_localize(None)
    for col in ["open", "high", "low", "close", "vwap", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["trades"] = df["trades"].astype(int)
    df["token"] = token
    return df[OHLCV_COLUMNS].sort_values("date").reset_index(drop=True)


def drop_incomplete_candle(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop candle currently in progress so only fully closed UTC daily candles are retained."""
    now = pd.Timestamp.now(tz="UTC").tz_localize(None) if now is None else now
    return df[df["date"] + pd.Timedelta(days=1) <= now].reset_index(drop=True)


def fetch_all_tokens(tokens: list[str] | None = None, pause: float = 1.0) -> pd.DataFrame:
    """Fetch closed daily candles for all 8 supported tokens respecting rate limits."""
    tokens = SUPPORTED_TOKENS if tokens is None else [t.upper() for t in tokens]
    frames = []
    for t in tokens:
        logger.info("Fetching daily candles for %s from Kraken REST API...", t)
        df_tok = fetch_kraken_daily(t)
        df_tok = drop_incomplete_candle(df_tok)
        frames.append(df_tok)
        time.sleep(pause)

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["token", "date"]).reset_index(drop=True)


def load_raw_data(data_dir: str | Path = "data/raw/student_a", refresh: bool = False) -> pd.DataFrame:
    """Load cached raw multi-token dataset or fetch freshly from Kraken API."""
    data_path = Path(data_dir) / "kraken_ohlcv_daily.csv"
    if data_path.exists() and not refresh:
        logger.info("Loading cached raw multi-token data from %s", data_path)
        df = pd.read_csv(data_path)
        df["date"] = pd.to_datetime(df["date"])
        return df

    logger.info("Fetching fresh dataset across 8 tokens from Kraken REST API...")
    df = fetch_all_tokens()
    data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_path, index=False)
    logger.info("Saved fresh dataset snapshot to %s", data_path)
    return df


def audit_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Perform rigorous data quality audit per token (dates, gaps, duplicates, missing, volume)."""
    rows = []
    for tok, g in df.groupby("token"):
        g = g.sort_values("date")
        dates = g["date"].dt.date
        date_min, date_max = dates.min(), dates.max()
        expected_days = (date_max - date_min).days + 1
        actual_days = len(g)
        gaps = expected_days - actual_days
        dups = g["date"].duplicated().sum()
        nulls = g[["open", "high", "low", "close", "volume"]].isna().sum().sum()
        neg_vols = (g["volume"] <= 0).sum()

        rows.append({
            "Token": tok,
            "Start Date": str(date_min),
            "End Date": str(date_max),
            "Candles": actual_days,
            "Expected Days": expected_days,
            "Temporal Gaps": int(gaps),
            "Duplicate Dates": int(dups),
            "Missing Values": int(nulls),
            "Non-Positive Volume": int(neg_vols),
        })

    return pd.DataFrame(rows).set_index("Token")
