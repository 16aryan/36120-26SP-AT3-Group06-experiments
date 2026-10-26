"""Unit test suite for Student A (Asset Performance Analytics).

Verifies:
1. Mathematical fidelity of API composite formula and clipping boundaries.
2. Owned features: DailyReturn, Return5, Return20, Momentum.
3. Peer feature definitions: TrendStrength, Volatility20, RelativeVolume.
4. Embargoed time-series split logic (no lookahead data leakage).
5. Missing-value resilience in XGBoost inference during peer outages.
6. Performance band categorization.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.student_a.features import (
    HORIZON,
    compute_api_components,
    compute_token_features,
    performance_band,
)
from src.student_a.modeling import (
    PEER_OUTAGES,
    date_split,
    fit_xgboost,
    simulate_outage_data,
)


def test_api_component_clipping_and_weights():
    """Verify that components clip properly and weighted sum produces bounded API in [0, 100]."""
    # Extreme positive values
    rs, ts, rv, ps, api = compute_api_components(
        return20=np.array([1.5, -1.0]),
        trend_strength=np.array([0.5, -0.5]),
        relative_volume=np.array([5.0, 0.0]),
        volatility20=np.array([0.0, 0.5]),
    )

    # Positive extreme check
    assert rs.iloc[0] == pytest.approx(1.0)
    assert ts.iloc[0] == pytest.approx(1.0)
    assert rv.iloc[0] == pytest.approx(1.0)
    assert ps.iloc[0] == pytest.approx(1.0)
    assert api.iloc[0] == pytest.approx(100.0)

    # Negative extreme check
    assert rs.iloc[1] == pytest.approx(0.0)
    assert ts.iloc[1] == pytest.approx(0.0)
    assert rv.iloc[1] == pytest.approx(0.0)
    assert ps.iloc[1] == pytest.approx(0.5)
    assert api.iloc[1] == pytest.approx(5.0)


def test_performance_band_mapping():
    """Test mapping of continuous API scores to 5 decision bands."""
    scores = pd.Series([10.0, 30.0, 50.0, 70.0, 90.0])
    bands = performance_band(scores)
    assert bands.tolist() == ["Weak", "Underperforming", "Neutral", "Strong", "Outperforming"]


def test_feature_engineering_properties():
    """Verify rolling window sizes, column presence, and shift horizon on dummy series."""
    dates = pd.date_range("2025-01-01", periods=50, freq="D")
    df_dummy = pd.DataFrame({
        "date": dates,
        "token": "BTC",
        "open": np.linspace(100, 150, 50),
        "high": np.linspace(105, 155, 50),
        "low": np.linspace(95, 145, 50),
        "close": np.linspace(100, 150, 50),
        "volume": np.ones(50) * 1000.0,
    })

    feat_df = compute_token_features(df_dummy)

    assert "DailyReturn" in feat_df.columns
    assert "Return5" in feat_df.columns
    assert "Return20" in feat_df.columns
    assert "Momentum" in feat_df.columns
    assert "TrendStrength" in feat_df.columns
    assert "Volatility20" in feat_df.columns
    assert "RelativeVolume" in feat_df.columns
    assert "target_api_t7" in feat_df.columns

    # First 19 rows of Return20 must be NaN
    assert feat_df["Return20"].iloc[:19].isna().all()
    assert pd.notna(feat_df["Return20"].iloc[20])

    # Final 7 rows of target_api_t7 must be NaN (future ground truth unobserved)
    assert feat_df["target_api_t7"].iloc[-7:].isna().all()
    assert pd.notna(feat_df["target_api_t7"].iloc[-8])


def test_embargoed_date_split():
    """Verify that chronological date split maintains embargo gaps between partitions."""
    dates = pd.date_range("2025-01-01", periods=100, freq="D")
    s_dates = pd.Series(dates)

    train_m, val_m, test_m = date_split(s_dates, val_frac=0.15, test_frac=0.15, gap=HORIZON)

    train_max = s_dates[train_m].max()
    val_min = s_dates[val_m].min()
    val_max = s_dates[val_m].max()
    test_min = s_dates[test_m].min()

    # Verify 7-day embargo gap
    assert (val_min - train_max).days == HORIZON + 1
    assert (test_min - val_max).days == HORIZON + 1


def test_xgboost_missing_value_tolerance():
    """Verify XGBoost regressor natively tolerates NaNs during peer service outages."""
    np.random.seed(42)
    X_train = pd.DataFrame({
        "Return20": np.random.normal(0, 0.05, 100),
        "TrendStrength": np.random.normal(0, 0.03, 100),
        "RelativeVolume": np.random.uniform(0.5, 2.0, 100),
        "Volatility20": np.random.uniform(0.01, 0.08, 100),
    })
    y_train = pd.Series(np.random.uniform(30, 80, 100))

    model = fit_xgboost(X_train, y_train, params={"n_estimators": 10, "max_depth": 2})

    # Test peer outage scenarios
    for scenario in PEER_OUTAGES:
        X_test = simulate_outage_data(X_train.iloc[:10], scenario)
        preds = model.predict(X_test)
        assert len(preds) == 10
        assert not np.isnan(preds).any()


# ---------------------------------------------------------------------------------------------------------------
# Additional tests: target alignment, no look-ahead leakage, metrics, outage masking, cleaning counts
# ---------------------------------------------------------------------------------------------------------------
from src.student_a.features import (  # noqa: E402
    CORE_MODEL_FEATURES,
    WINDOW,
    build_panel_dataset,
    get_clean_supervised_dataset,
)
from src.student_a.modeling import evaluate_regression, normalised_gain_importance  # noqa: E402


def _ohlcv(days: int = 90, token: str = "BTC", seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, days)))
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=days, tz="UTC"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.uniform(900, 1100, days),
            "token": token,
        }
    )


def test_target_is_current_api_shifted_seven_days():
    """The label at day t must equal the index observed at day t+7 (a genuine forecast, not a leak)."""
    out = compute_token_features(_ohlcv()).reset_index(drop=True)
    valid = out["target_api_t7"].notna()
    shifted = out["CurrentAPI"].shift(-HORIZON)
    pd.testing.assert_series_equal(out.loc[valid, "target_api_t7"], shifted[valid], check_names=False)
    assert out["target_api_t7"].iloc[-HORIZON:].isna().all()  # the last 7 days have no label


def test_features_at_day_t_ignore_future_prices():
    """Shocking prices after day t must not change any model feature at or before day t."""
    base = compute_token_features(_ohlcv())
    shocked_input = _ohlcv()
    shocked_input.loc[60:, "close"] *= 5
    shocked = compute_token_features(shocked_input)
    for feature in CORE_MODEL_FEATURES:
        pd.testing.assert_series_equal(base[feature].iloc[:60], shocked[feature].iloc[:60])


def test_clean_dataset_drops_warmup_and_unlabelled_rows_per_token():
    raw = pd.concat([_ohlcv(90, "BTC", 1), _ohlcv(90, "ETH", 2)], ignore_index=True)
    clean = get_clean_supervised_dataset(build_panel_dataset(raw))
    per_token = clean.groupby("token").size()
    assert (per_token == 90 - WINDOW - HORIZON).all()  # 63 labelled rows per coin
    assert clean[CORE_MODEL_FEATURES + ["target_api_t7"]].notna().all().all()


def test_evaluate_regression_matches_reference_metrics_and_clips():
    y_true = np.array([20.0, 50.0, 70.0, 90.0])
    y_pred = np.array([30.0, 40.0, 150.0, 60.0])  # 150 must be clipped to 100
    metrics = evaluate_regression(y_true, y_pred)
    clipped = np.clip(y_pred, 0, 100)
    assert metrics["RMSE"] == pytest.approx(float(np.sqrt(np.mean((y_true - clipped) ** 2))), abs=1e-4)
    assert metrics["MAE"] == pytest.approx(float(np.mean(np.abs(y_true - clipped))), abs=1e-4)
    assert metrics["Recall_High"] == pytest.approx(0.5)  # 70 caught, 90 missed (predicted 60)


def test_recall_is_one_when_no_high_performers_exist():
    assert evaluate_regression(np.array([10.0, 20.0]), np.array([15.0, 25.0]))["Recall_High"] == 1.0


def test_normalised_importance_sums_to_one_and_covers_all_features():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 4)), columns=CORE_MODEL_FEATURES)
    y = 40 + 10 * X["Return20"] + 5 * X["TrendStrength"] + rng.normal(size=200)
    model = fit_xgboost(X, y, params={"n_estimators": 30, "max_depth": 2})
    importance = normalised_gain_importance(model, CORE_MODEL_FEATURES)
    assert set(importance) == set(CORE_MODEL_FEATURES)
    assert sum(importance.values()) == pytest.approx(1.0, abs=0.01)
    assert importance["Return20"] > importance["Volatility20"]


def test_outage_simulation_masks_only_peer_columns_and_rejects_unknown_scenarios():
    frame = compute_token_features(_ohlcv()).dropna(subset=CORE_MODEL_FEATURES)
    out = simulate_outage_data(frame, "student_b_down")
    assert out["TrendStrength"].isna().all()
    pd.testing.assert_series_equal(out["Return20"], frame["Return20"])
    pd.testing.assert_series_equal(out["RelativeVolume"], frame["RelativeVolume"])
    assert not frame["TrendStrength"].isna().any()  # the input frame is not modified
    with pytest.raises(ValueError, match="Unknown outage scenario"):
        simulate_outage_data(frame, "student_z_down")
