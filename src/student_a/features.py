"""Feature engineering, target formulation, and carry-window mechanics for Student A.

Group 06 · UTS 36120 Advanced Machine Learning Applications (Spring 2026).
Student Name: Aryan Goel (26040826) - Role: Student A (Asset Performance Analytics)

Owned by Student A (served by Student A ``POST /features`` endpoint):
    DailyReturn = (Close_t - Close_{t-1}) / Close_{t-1}
    Return5     = (Close_t - Close_{t-5}) / Close_{t-5}
    Return20    = (Close_t - Close_{t-20}) / Close_{t-20}
    Momentum    = Close_t - Close_{t-20}

Peer features required by the Asset Performance Index (API) model:
    TrendStrength  = (SMA_5 / SMA_20) - 1.0          (Owned by Student B)
    Volatility20   = 20-day rolling std of DailyReturn (Owned by Student C)
    RelativeVolume = Volume_t / SMA_20(Volume)         (Owned by Student D)

Asset Performance Index (API) composite formula:
    RS = min(max((Return20 + 0.20) / 0.40, 0), 1)
    TS = min(max((TrendStrength + 0.10) / 0.20, 0), 1)
    RV = min(max(RelativeVolume, 0), 2) / 2.0
    PS = 1.0 - Volatility20
    API = 100 * (0.40 * RS + 0.30 * TS + 0.20 * RV + 0.10 * PS)

Forecasting Target:
    target_api_t7 = API at horizon t+7, evaluated strictly per token using backward-looking data at t.

Carry-window mechanics:
    The 20-day window that determines API at t+7 covers calendar days [t-12, t+7].
    Therefore, 13 of the 20 days (65%) are already fixed and observed at day t.
    We compute carry-window features (Return13, Trend13, Volatility13, RelativeVolume13, CarryAPI)
    to establish a structural carry-forward baseline and evaluate residual correction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 20
HORIZON = 7
CARRY_WINDOW = WINDOW - HORIZON  # 13 days of the future 20-day window observed at time t

STUDENT_A_OWNED_FEATURES: list[str] = [
    "DailyReturn",
    "Return5",
    "Return20",
    "Momentum",
]

REQUIRED_INPUTS: dict[str, str] = {
    "Return20": "student_a",
    "TrendStrength": "student_b",
    "Volatility20": "student_c",
    "RelativeVolume": "student_d",
}

CORE_MODEL_FEATURES: list[str] = [
    "Return20",
    "TrendStrength",
    "RelativeVolume",
    "Volatility20",
]

CARRY_FEATURES: list[str] = [
    "CurrentAPI",
    "Return13",
    "Trend13",
    "Volatility13",
    "RelativeVolume13",
    "CarryAPI",
]

ALL_CANDIDATE_FEATURES: list[str] = CORE_MODEL_FEATURES + CARRY_FEATURES


def compute_api_components(
    return20: pd.Series | np.ndarray,
    trend_strength: pd.Series | np.ndarray,
    relative_volume: pd.Series | np.ndarray,
    volatility20: pd.Series | np.ndarray,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute individual scaled components (RS, TS, RV, PS) and composite API (0-100)."""
    # 1. Return Strength: 20-day return clipped between -20% and +20%
    rs = np.clip((return20 + 0.20) / 0.40, 0.0, 1.0)

    # 2. Trend Strength: MA5/MA20 alignment clipped between -10% and +10%
    ts = np.clip((trend_strength + 0.10) / 0.20, 0.0, 1.0)

    # 3. Relative Volume: Volume vs 20-day SMA volume, capped at 2x
    rv = np.clip(relative_volume, 0.0, 2.0) / 2.0

    # 4. Price Stability: 1.0 - 20-day return volatility
    ps = 1.0 - volatility20

    # Composite index bounded between 0 and 100
    api = 100.0 * (0.40 * rs + 0.30 * ts + 0.20 * rv + 0.10 * ps)
    return pd.Series(rs), pd.Series(ts), pd.Series(rv), pd.Series(ps), pd.Series(api)


def performance_band(score: float | pd.Series) -> str | pd.Series:
    """Categorize continuous 0-100 API into 5 actionable investor decision bands."""
    def _band(val: float) -> str:
        if pd.isna(val):
            return "Unknown"
        if val < 25.0:
            return "Weak"
        if val < 45.0:
            return "Underperforming"
        if val < 65.0:
            return "Neutral"
        if val < 80.0:
            return "Strong"
        return "Outperforming"

    if isinstance(score, pd.Series):
        return score.map(_band)
    return _band(score)


def compute_token_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute all Student A owned, peer, target, and carry-window features for a single token."""
    df = df.sort_values("date").copy()
    close = df["close"]
    volume = df["volume"]

    # 1. Student A Owned Features
    df["DailyReturn"] = close.pct_change()
    df["Return5"] = close.pct_change(5)
    df["Return20"] = close.pct_change(WINDOW)
    df["Momentum"] = close - close.shift(WINDOW)

    # 2. Peer Features (computed locally for training)
    ma5 = close.rolling(window=5, min_periods=5).mean()
    ma20 = close.rolling(window=WINDOW, min_periods=WINDOW).mean()
    df["TrendStrength"] = (ma5 / ma20) - 1.0

    df["Volatility20"] = df["DailyReturn"].rolling(window=WINDOW, min_periods=WINDOW).std()

    sma20_vol = volume.rolling(window=WINDOW, min_periods=WINDOW).mean()
    df["RelativeVolume"] = np.where(sma20_vol > 0, volume / sma20_vol, np.nan)

    # 3. Contemporaneous API and Components
    rs, ts, rv, ps, api = compute_api_components(
        return20=df["Return20"],
        trend_strength=df["TrendStrength"],
        relative_volume=df["RelativeVolume"],
        volatility20=df["Volatility20"],
    )
    df["RS"] = rs.values
    df["TS"] = ts.values
    df["RV"] = rv.values
    df["PS"] = ps.values
    df["CurrentAPI"] = api.values

    # 4. Target Variable: Forward API at t+7
    df["target_api_t7"] = df["CurrentAPI"].shift(-HORIZON)

    # 5. Carry-Window Features (over the 13 days of the [t-12, t+7] window already known at t)
    df["Return13"] = close.pct_change(CARRY_WINDOW)
    ma13 = close.rolling(window=CARRY_WINDOW, min_periods=CARRY_WINDOW).mean()
    df["Trend13"] = (ma5 / ma13) - 1.0
    df["Volatility13"] = df["DailyReturn"].rolling(window=CARRY_WINDOW, min_periods=CARRY_WINDOW).std()
    sma13_vol = volume.rolling(window=CARRY_WINDOW, min_periods=CARRY_WINDOW).mean()
    df["RelativeVolume13"] = np.where(sma13_vol > 0, volume / sma13_vol, np.nan)

    _, _, _, _, carry_api = compute_api_components(
        return20=df["Return13"],
        trend_strength=df["Trend13"],
        relative_volume=df["RelativeVolume13"],
        volatility20=df["Volatility13"],
    )
    df["CarryAPI"] = carry_api.values

    # 6. Performance Band Labels
    df["current_band"] = performance_band(df["CurrentAPI"])
    df["target_band"] = performance_band(df["target_api_t7"])

    return df


def build_panel_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Compute features across all tokens and combine into a multi-token panel dataset."""
    frames = []
    for tok, g in raw_df.groupby("token"):
        feat_g = compute_token_features(g)
        frames.append(feat_g)

    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["date", "token"]).reset_index(drop=True)


def get_clean_supervised_dataset(panel_df: pd.DataFrame) -> pd.DataFrame:
    """Filter out warm-up rows (first 20 days) and unlabelled forward rows (last 7 days)."""
    # Drop rows missing core features or the forward target
    clean = panel_df.dropna(subset=CORE_MODEL_FEATURES + ["target_api_t7"]).copy()
    return clean.sort_values(["date", "token"]).reset_index(drop=True)
