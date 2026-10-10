"""Feature engineering and target construction for the Market Risk Index (Student B).

Owned by Student B (served by the Student B ``/features`` endpoint):
    MA5           = mean(Close_t .. Close_t-4)
    MA20          = mean(Close_t .. Close_t-19)
    TrendStrength = MA5 / MA20 - 1

Required by the MRI model (owned by peers, recomputed here for training):
    Return20      = (Close_t - Close_t-20) / Close_t-20                      Student A
    Volatility20  = std(DailyReturn_t .. DailyReturn_t-19)                   Student C
    MaxPrice20    = max(High_t .. High_t-19)                                 Student C
    GR            = mean(|Open_t - Close_t-1| / Close_t-1) over 20 days      Student C

The brief does not give a window for GR; 20 days is used to match the other
Student C features.

Market Risk Index at day t:
    DR  = (MaxPrice20 - Close_t) / MaxPrice20         RR  = |min(Return20, 0)|
    VRN = min(Volatility20 / 0.10, 1)                 DRN = min(DR / 0.40, 1)
    RRN = min(RR / 0.30, 1)                           GRN = min(GR / 0.10, 1)
    MRI = 100 * (0.40 VRN + 0.30 DRN + 0.20 RRN + 0.10 GRN)

The modelling target is MRI at t+7, built per token with only data up to t as input.

Carry-window features (engineered by Student B for the MRI model):
    The 20-day window that defines MRI at t+7 runs from t-12 to t+7, so 13 of its 20
    days are already observed at t. Volatility13, Drawdown13, Return13 and Gap13 are
    computed over those 13 days, and CarryMRI is the MRI they imply if nothing else
    happens. CarryMRI is the anchor the LightGBM model corrects.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WINDOW = 20
HORIZON = 7
CARRY_WINDOW = WINDOW - HORIZON  # days of the t+7 window already observed at t

OWNED_FEATURES = ["MA5", "MA20", "TrendStrength"]
CARRY_FEATURES = ["Volatility13", "Drawdown13", "Return13", "CarryMRI"]

# Inputs the brief requires for the MRI model, and the peer service that owns each
REQUIRED_INPUTS: dict[str, str] = {
    "Return20": "student_a",
    "Volatility20": "student_c",
    "MaxPrice20": "student_c",
    "GR": "student_c",
}

# Final model inputs (chosen in notebooks/02_student_b_mri_experiment.ipynb, section D).
# MaxPrice20 enters as DrawdownRisk because a raw price level is not comparable
# across tokens or over time; CurrentMRI is today's index built from the same inputs.
PEER_DERIVED_FEATURES = ["Return20", "Volatility20", "DrawdownRisk", "GR", "CurrentMRI"]
MODEL_FEATURES = PEER_DERIVED_FEATURES + CARRY_FEATURES
ANCHOR = "CarryMRI"  # prediction = clip(CarryMRI + LightGBM correction, 0, 100)

MRI_WEIGHTS = {"VRN": 0.40, "DRN": 0.30, "RRN": 0.20, "GRN": 0.10}

# Reporting bands for the 0-100 index (see notebook section C.4)
RISK_BANDS = [(0.0, "Low"), (20.0, "Moderate"), (40.0, "High"), (60.0, "Extreme")]


def _per_token(df: pd.DataFrame, func) -> pd.DataFrame:
    """Apply ``func`` to each token's date-sorted history and stitch the result back."""
    parts = [func(g.sort_values("date").copy()) for _, g in df.groupby("token", sort=False)]
    return pd.concat(parts, ignore_index=True)


def add_owned_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA5, MA20 and TrendStrength (Student B owned features)."""

    def _calc(g: pd.DataFrame) -> pd.DataFrame:
        g["MA5"] = g["close"].rolling(5, min_periods=5).mean()
        g["MA20"] = g["close"].rolling(WINDOW, min_periods=WINDOW).mean()
        g["TrendStrength"] = g["MA5"] / g["MA20"] - 1.0
        return g

    return _per_token(df, _calc)


def add_peer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the peer-owned inputs of the MRI model (DailyReturn, Return20, Volatility20, MaxPrice20, GR)."""

    def _calc(g: pd.DataFrame) -> pd.DataFrame:
        close, prev_close = g["close"], g["close"].shift(1)
        g["DailyReturn"] = close / prev_close - 1.0
        g["Return20"] = close / close.shift(WINDOW) - 1.0
        g["Volatility20"] = g["DailyReturn"].rolling(WINDOW, min_periods=WINDOW).std()
        g["MaxPrice20"] = g["high"].rolling(WINDOW, min_periods=WINDOW).max()
        gap = (g["open"] - prev_close).abs() / prev_close
        g["GR"] = gap.rolling(WINDOW, min_periods=WINDOW).mean()
        return g

    return _per_token(df, _calc)


def add_carry_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the 13-day carry-window features and CarryMRI (Student B engineered)."""

    def _calc(g: pd.DataFrame) -> pd.DataFrame:
        k = CARRY_WINDOW
        close, prev_close = g["close"], g["close"].shift(1)
        daily_return = close / prev_close - 1.0
        max_price13 = g["high"].rolling(k, min_periods=k).max()
        gap13 = ((g["open"] - prev_close).abs() / prev_close).rolling(k, min_periods=k).mean()
        g["Volatility13"] = daily_return.rolling(k, min_periods=k).std()
        g["Drawdown13"] = (max_price13 - close) / max_price13
        g["Return13"] = close / close.shift(k) - 1.0
        g["CarryMRI"] = mri_components(g["Return13"], g["Volatility13"], max_price13, close, gap13)["MRI"].to_numpy()
        return g

    return _per_token(df, _calc)


def mri_components(
    return20: pd.Series | np.ndarray | float,
    volatility20: pd.Series | np.ndarray | float,
    max_price20: pd.Series | np.ndarray | float,
    close: pd.Series | np.ndarray | float,
    gr: pd.Series | np.ndarray | float,
) -> pd.DataFrame:
    """Intermediate variables and the MRI. Missing inputs propagate to NaN."""
    return20, volatility20, max_price20, close, gr = (
        np.asarray(x, dtype=float) for x in (return20, volatility20, max_price20, close, gr)
    )
    dr = (max_price20 - close) / max_price20
    rr = np.abs(np.minimum(return20, 0.0))
    out = pd.DataFrame(
        {
            "DR": np.atleast_1d(dr),
            "RR": np.atleast_1d(rr),
            "VRN": np.atleast_1d(np.minimum(volatility20 / 0.10, 1.0)),
            "DRN": np.atleast_1d(np.minimum(dr / 0.40, 1.0)),
            "RRN": np.atleast_1d(np.minimum(rr / 0.30, 1.0)),
            "GRN": np.atleast_1d(np.minimum(gr / 0.10, 1.0)),
        }
    )
    out["MRI"] = 100.0 * sum(w * out[c] for c, w in MRI_WEIGHTS.items())
    return out


def derive_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Turn the required inputs (+ close) into the model's feature columns.

    Used identically in training and in the API, so a missing peer input produces
    the same NaN pattern in both places.
    """
    comp = mri_components(
        frame["Return20"], frame["Volatility20"], frame["MaxPrice20"], frame["close"], frame["GR"]
    )
    out = frame.copy()
    out["DrawdownRisk"] = comp["DR"].to_numpy()
    out["CurrentMRI"] = comp["MRI"].to_numpy()
    return out


def risk_band(mri: float | pd.Series | np.ndarray):
    """Map MRI values to Low / Moderate / High / Extreme."""
    edges = [b for b, _ in RISK_BANDS[1:]]
    labels = [name for _, name in RISK_BANDS]
    idx = np.digitize(np.asarray(mri, dtype=float), edges)
    banded = np.asarray(labels, dtype=object)[idx]
    return banded if np.ndim(mri) else str(banded)


def build_dataset(ohlcv: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Full modelling table: one row per token-day with features at t and MRI at t+horizon.

    Rows still contain warm-up NaNs (first 20 days) and the last ``horizon`` days have
    no target; the caller decides how to drop them.
    """
    df = add_carry_features(add_peer_features(add_owned_features(ohlcv)))
    comp = mri_components(df["Return20"], df["Volatility20"], df["MaxPrice20"], df["close"], df["GR"])
    df = pd.concat([df.reset_index(drop=True), comp], axis=1)
    df = derive_model_features(df)

    def _target(g: pd.DataFrame) -> pd.DataFrame:
        # Shift by date, not by row, so a missing day can never pair t with the wrong future
        future = g.set_index("date")["MRI"]
        g["target_date"] = g["date"] + pd.Timedelta(days=horizon)
        g["target_MRI"] = future.reindex(g["target_date"]).to_numpy()
        return g

    return _per_token(df, _target)
