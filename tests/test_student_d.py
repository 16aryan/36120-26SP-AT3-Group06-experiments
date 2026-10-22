"""Contract tests for Student D's TOR experiment code."""

import numpy as np
import pandas as pd

from src.student_d.features import (
    LABELS,
    MODEL_FEATURES,
    add_features,
    build_dataset,
    tor_score,
    tor_class,
)
from src.student_d.modeling import chronological_splits, outage_augment


def test_tor_formula_and_exact_boundaries():
    # M=.5, T=1, V=.5, R=.5 => .20+.30+.10-.05 = .55 (Hold).
    assert np.isclose(tor_score(0.0, 1.0, 1.0, 1.0, 0.05), 0.55)
    assert [tor_class(x) for x in [0.1999, 0.2, 0.4, 0.6, 0.8]] == list(range(5))
    assert LABELS == ["Strong Sell", "Sell", "Hold", "Buy", "Strong Buy"]


def test_relative_volume_is_own_20_day_feature():
    days = pd.date_range("2025-01-01", periods=30)
    frame = pd.DataFrame({"date": days, "token": "BTC", "close": 100.0,
                          "volume": [1.0] * 19 + [2.0] + [1.0] * 10})
    out = add_features(frame)
    assert np.isnan(out.loc[18, "SMA20Volume"])
    assert np.isclose(out.loc[19, "SMA20Volume"], 1.05)
    assert np.isclose(out.loc[19, "RelativeVolume"], 2 / 1.05)


def test_target_is_seven_calendar_days_per_token_and_gap_stays_missing():
    days = pd.date_range("2025-01-01", periods=45).difference(pd.DatetimeIndex(["2025-02-01"]))
    frames = [pd.DataFrame({"date": days, "token": token,
                            "close": np.linspace(100, 120, len(days)) * scale,
                            "volume": 100.0})
              for token, scale in [("BTC", 1), ("ETH", 2)]]
    out = build_dataset(pd.concat(frames, ignore_index=True))
    btc = out[out.token == "BTC"].set_index("date")
    assert pd.isna(btc.loc[pd.Timestamp("2025-01-25"), "target_class"])
    assert pd.isna(btc.loc[pd.Timestamp("2025-02-02"), "Volatility20"])
    assert pd.isna(btc.loc[pd.Timestamp("2025-02-07"), "target_class"])
    assert pd.Timestamp(btc.loc[pd.Timestamp("2025-01-21"), "target_date"]) == pd.Timestamp("2025-01-28")


def test_split_purges_future_label_overlap():
    days = pd.date_range("2024-01-01", periods=200)
    frame = pd.DataFrame({"date": days, "target_date": days + pd.Timedelta(days=7),
                          "token": "BTC", "target_class": 2})
    parts = chronological_splits(frame, validation_fraction=.2, test_fraction=.2)
    assert parts["train"].target_date.max() < parts["validation"].date.min()
    assert parts["validation"].target_date.max() < parts["test"].date.min()


def test_outage_augmentation_covers_each_peer_and_all():
    x = pd.DataFrame({name: [float(i + 1)] for i, name in enumerate(MODEL_FEATURES)})
    y = pd.Series([2])
    xa, ya = outage_augment(x, y)
    assert len(xa) == len(ya) == 5
    assert xa.iloc[-1][["Return20", "MA5", "MA20", "Volatility20"]].isna().all()
    assert np.isfinite(xa.iloc[-1]["RelativeVolume"])
