"""Causal daily features and exact t+7 Trend Category labels for Student C.

Schema follows A/B: lowercase OHLC, ``date``, ``token``; UTC day-start dates
identify candles available only AFTER that UTC day closes. Rates are fractions.
GR uses a trailing 20-day mean by assumption (the brief leaves it unspecified).
Missing days are inserted, never filled. Rolling windows require their full
valid observation count (five for MA5, twenty for the other rolling features),
so they represent calendar days rather than an arbitrary set of available rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_complex_dtype

from src.student_b.data import SUPPORTED_TOKENS, reindex_daily
from src.student_b.features import add_owned_features as add_student_b_features

WINDOW = 20
HORIZON = 7
MODEL_FEATURES = ["MA5", "MA20", "Return20"]
OWNED_FEATURES = ["Volatility20", "MaxPrice20", "MaxDrawdown", "GR"]
CLASS_LABELS = ["Strong Downtrend", "Downtrend", "Sideways", "Uptrend", "Strong Uptrend"]
CLASS_TO_ID = {label: i for i, label in enumerate(CLASS_LABELS)}
TARGET = "target_TC_t7"
PRICE_COLUMNS = ["open", "high", "low", "close"]


def prepare_daily_history(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate a copy, normalize UTC dates and insert each token's missing days.

    Bad schema, dates, duplicates, negative/infinite/non-numeric prices or OHLC
    contradictions raise ValueError. Zero prices represent unavailable prices
    and become NaN. Existing NaNs remain missing; the caller's data is unchanged.
    Extra columns (e.g. volume, marketCap, source) are retained.
    """
    if not isinstance(raw, pd.DataFrame) or raw.empty:
        raise ValueError("Expected a non-empty OHLC DataFrame")
    required = {"date", "token", *PRICE_COLUMNS}
    missing = required.difference(raw.columns)
    if missing or not raw.columns.is_unique:
        raise ValueError(f"Missing columns or duplicate column names: {sorted(missing)}")
    out = raw.copy(deep=True)
    try:
        dates = pd.to_datetime(out["date"], utc=True, errors="raise", format="mixed")
    except (ValueError, TypeError) as exc:
        raise ValueError("Dates must be valid UTC daily candle timestamps") from exc
    if dates.isna().any() or not dates.eq(dates.dt.normalize()).all():
        raise ValueError("Dates must identify midnight UTC daily candles")
    out["date"] = dates.dt.tz_localize(None)
    if out["token"].isna().any() or not out["token"].map(lambda x: isinstance(x, str)).all():
        raise ValueError("Tokens must be non-missing strings")
    out["token"] = out["token"].str.strip().str.upper()
    if not out["token"].isin(SUPPORTED_TOKENS).all():
        raise ValueError(f"Unsupported tokens; expected one of {SUPPORTED_TOKENS}")
    if out.duplicated(["token", "date"]).any():
        raise ValueError("Duplicate token/date observations; resolve source precedence first")
    for col in PRICE_COLUMNS:
        if (is_bool_dtype(out[col]) or is_complex_dtype(out[col])
                or out[col].map(lambda x: isinstance(x, (bool, np.bool_, complex))).any()):
            raise ValueError(f"{col} must contain real numeric prices, not booleans or complex values")
        try:
            values = pd.to_numeric(out[col], errors="raise").astype(float)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"{col} must contain numeric prices") from exc
        if np.isinf(values).any() or values.lt(0).any():
            raise ValueError(f"{col} contains negative or infinite prices")
        out[col] = values.mask(values.eq(0))
    invalid = out["high"].lt(out["low"])
    for col in ["open", "close"]:
        invalid |= out[col].gt(out["high"]) | out[col].lt(out["low"])
    if invalid.any():
        raise ValueError("Inconsistent OHLC range")
    return reindex_daily(out).sort_values(["date", "token"]).reset_index(drop=True)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    return (numerator / denominator.where(denominator.gt(0))).replace([np.inf, -np.inf], np.nan)


def add_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Return required peer predictors and all four owned features, per token.

    Reuses B's MA5/MA20 helper. Explicit returns match A on complete histories,
    while avoiding A's pct_change implicit filling on missing observations.
    DailyReturn/Return20 are always recomputed from prices, not trusted input.
    """
    daily = add_student_b_features(prepare_daily_history(raw))
    parts = []
    for _, g in daily.groupby("token", sort=False):
        g = g.sort_values("date").copy()
        close, previous = g["close"], g["close"].shift(1)
        g["DailyReturn"] = _safe_ratio(close, previous) - 1.0
        g["Return20"] = _safe_ratio(close, close.shift(WINDOW)) - 1.0
        g["Volatility20"] = g["DailyReturn"].rolling(WINDOW, min_periods=WINDOW).std(ddof=1)
        g["MaxPrice20"] = g["high"].rolling(WINDOW, min_periods=WINDOW).max()
        g["MaxDrawdown"] = _safe_ratio(g["MaxPrice20"] - close, g["MaxPrice20"])
        gap = _safe_ratio((g["open"] - previous).abs(), previous)
        g["GR"] = gap.rolling(WINDOW, min_periods=WINDOW).mean()
        parts.append(g)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "token"]).reset_index(drop=True)


def trend_score(frame: pd.DataFrame) -> pd.Series:
    """Official contemporaneous TrendScore; missing/invalid inputs yield NaN."""
    values = frame[MODEL_FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    values = values.where(np.isfinite(values))
    ma5 = values["MA5"].where(values["MA5"].gt(0))
    return 0.7 * (_safe_ratio(ma5, values["MA20"]) - 1.0) + 0.3 * values["Return20"]


def classify_trend(scores: pd.Series) -> pd.Series:
    """Exact brief intervals, with no rounding/tolerance at threshold boundaries.

    -0.10 -> Downtrend; -0.02 and +0.02 -> Sideways; +0.10 -> Uptrend.
    NaN and infinity remain pd.NA, never silently becoming Sideways.
    """
    s = pd.to_numeric(scores, errors="raise").astype(float)
    s = s.where(np.isfinite(s))
    out = pd.Series(pd.NA, index=s.index, dtype="string", name="CurrentTC")
    out.loc[s.lt(-0.10)] = CLASS_LABELS[0]
    out.loc[s.ge(-0.10) & s.lt(-0.02)] = CLASS_LABELS[1]
    out.loc[s.ge(-0.02) & s.le(0.02)] = CLASS_LABELS[2]
    out.loc[s.gt(0.02) & s.le(0.10)] = CLASS_LABELS[3]
    out.loc[s.gt(0.10)] = CLASS_LABELS[4]
    return out


def build_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    """Features at t, current TC, and TC at t+7 matched on token/calendar date.

    Retains inserted days, warm-up rows and unknown future targets for auditing.
    Use get_supervised_dataset to select trainable rows. Never shift after
    dropping missing observations: doing so would change the forecast horizon.
    """
    frame = add_features(raw)
    frame["TrendScore"] = trend_score(frame)
    frame["CurrentTC"] = classify_trend(frame["TrendScore"])
    frame["target_date"] = frame["date"] + pd.Timedelta(days=HORIZON)
    parts = []
    for _, g in frame.groupby("token", sort=False):
        g = g.copy()
        lookup = g.set_index("date")["CurrentTC"]
        g[TARGET] = pd.array(lookup.reindex(g["target_date"]).to_numpy(), dtype="string")
        g["target_class_id"] = g[TARGET].map(CLASS_TO_ID).astype("Int64")
        parts.append(g)
    return pd.concat(parts, ignore_index=True).sort_values(["date", "token"]).reset_index(drop=True)


def get_supervised_dataset(panel: pd.DataFrame) -> pd.DataFrame:
    """Select finite predictors and known labels; owned risk features aren't inputs."""
    valid = np.isfinite(panel[MODEL_FEATURES]).all(axis=1) & panel[TARGET].notna()
    return panel.loc[valid].sort_values(["date", "token"]).reset_index(drop=True)
