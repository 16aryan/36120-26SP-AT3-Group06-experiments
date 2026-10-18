"""TOR definition and causal daily features. No values from after date t enter X_t."""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 7
LABELS = ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]
MODEL_FEATURES = ["Return20", "MA5", "MA20", "Volatility20", "RelativeVolume"]
PEER_FEATURES = {"student_a": ["Return20"], "student_b": ["MA5", "MA20"],
                 "student_c": ["Volatility20"]}


def tor_score(return20, ma5, ma20, relative_volume, volatility20):
    """Apply the Canvas OS formula exactly; unknown components propagate as NaN."""
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (np.asarray(return20, dtype=float) + 0.20) / 0.40
        t = np.asarray(ma5, dtype=float) / np.asarray(ma20, dtype=float)
        v = np.minimum(np.asarray(relative_volume, dtype=float), 2.0) / 2.0
        r = np.minimum(np.asarray(volatility20, dtype=float) / 0.10, 1.0)
        score = 0.40 * m + 0.30 * t + 0.20 * v - 0.10 * r
    return float(score) if np.ndim(score) == 0 else score


def tor_class(score: float) -> int | float:
    if pd.isna(score):
        return np.nan
    return int(np.searchsorted([0.20, 0.40, 0.60, 0.80], score, side="right"))


def calendarize(frame: pd.DataFrame) -> pd.DataFrame:
    """Insert missing days, so a 20-row window is truly 20 consecutive days."""
    parts = []
    for token, part in frame.groupby("token", sort=True):
        g = part.copy()
        g["date"] = pd.to_datetime(g["date"], utc=True).dt.tz_localize(None).dt.normalize()
        g = g.sort_values("date").drop_duplicates("date", keep="last")
        days = pd.DataFrame({"date": pd.date_range(g.date.min(), g.date.max(), freq="D")})
        merged = days.merge(g.drop(columns="token"), on="date", how="left")
        merged.insert(1, "token", token)
        parts.append(merged)
    if not parts:
        raise ValueError("No daily rows supplied")
    return pd.concat(parts, ignore_index=True)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute Student D's features plus peer-equivalent training inputs."""
    parts = []
    for _, g in calendarize(frame).groupby("token", sort=False):
        g = g.copy()
        close = pd.to_numeric(g["close"], errors="coerce")
        volume = pd.to_numeric(g["volume"], errors="coerce")
        daily_return = close / close.shift(1) - 1.0
        g["Return20"] = close / close.shift(20) - 1.0
        g["MA5"] = close.rolling(5, min_periods=5).mean()
        g["MA20"] = close.rolling(20, min_periods=20).mean()
        g["Volatility20"] = daily_return.rolling(20, min_periods=20).std()
        g["SMA20Volume"] = volume.rolling(20, min_periods=20).mean()
        g["RelativeVolume"] = volume / g["SMA20Volume"].replace(0, np.nan)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def build_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """X at t, TOR at t+7 by calendar date and token; gaps cannot become labels."""
    df = add_features(frame)
    df["TOR"] = tor_score(df.Return20, df.MA5, df.MA20,
                          df.RelativeVolume, df.Volatility20)
    df["current_class"] = df.TOR.map(tor_class)
    df["target_date"] = df.date + pd.Timedelta(days=HORIZON)
    parts = []
    for _, g in df.groupby("token", sort=False):
        future = g.set_index("date")["TOR"]
        g = g.copy()
        g["target_score"] = g.target_date.map(future)
        g["target_class"] = g.target_score.map(tor_class)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)
