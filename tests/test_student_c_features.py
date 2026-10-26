"""Independent numerical, calendar, causality and teammate-parity checks."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.student_a.features import compute_token_features as a_features
from src.student_b.features import add_owned_features, add_peer_features
from src.student_c import features as c


def history(n=90, tokens=("BTC", "ETH")):
    parts = []
    for i, token in enumerate(tokens):
        rng = np.random.default_rng(i + 19)
        close = (100 + i * 300) * np.cumprod(1 + rng.normal(0, 0.025, n))
        open_ = np.r_[close[0], close[:-1]] * 1.003
        parts.append(pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=n), "token": token,
            "open": open_, "high": np.maximum(open_, close) * 1.01,
            "low": np.minimum(open_, close) * 0.99, "close": close, "volume": 1000.0,
        }))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("feature", c.OWNED_FEATURES)
def test_owned_formulas_against_explicit_windows(feature):
    raw = history(tokens=("BTC",))
    result = c.add_features(raw)
    for t in [20, 40, 75]:
        closes = raw.close.to_numpy()
        daily = closes[t - 19:t + 1] / closes[t - 20:t] - 1
        high = max(raw.high.iloc[t - 19:t + 1])
        gap = np.abs(raw.open.iloc[t - 19:t + 1].to_numpy() - closes[t - 20:t]) / closes[t - 20:t]
        expected = {
            "Volatility20": np.std(daily, ddof=1), "MaxPrice20": high,
            "MaxDrawdown": (high - closes[t]) / high, "GR": np.mean(gap),
        }
        assert result.loc[t, feature] == pytest.approx(expected[feature], rel=1e-12)


def test_predictors_and_score_against_independent_definitions():
    raw = history(tokens=("BTC",))
    row = c.build_dataset(raw).iloc[40]
    ma5, ma20 = raw.close.iloc[36:41].mean(), raw.close.iloc[21:41].mean()
    ret20 = raw.close.iloc[40] / raw.close.iloc[20] - 1
    assert row.MA5 == pytest.approx(ma5)
    assert row.MA20 == pytest.approx(ma20)
    assert row.Return20 == pytest.approx(ret20)
    assert row.TrendScore == pytest.approx(0.7 * (ma5 / ma20 - 1) + 0.3 * ret20)
    assert c.MODEL_FEATURES == ["MA5", "MA20", "Return20"]


@pytest.mark.parametrize("feature,first_valid", [
    ("MA5", 4), ("MA20", 19), ("Return20", 20), ("DailyReturn", 1),
    ("Volatility20", 20), ("MaxPrice20", 19), ("MaxDrawdown", 19), ("GR", 20),
])
def test_full_rolling_warmup(feature, first_valid):
    result = c.add_features(history(tokens=("BTC",)))
    assert result[feature].iloc[:first_valid].isna().all()
    assert pd.notna(result[feature].iloc[first_valid])


def test_maximum_exits_trailing_window():
    raw = history(tokens=("BTC",))
    raw.loc[10, "high"] = 9999
    result = c.add_features(raw)
    assert result.loc[29, "MaxPrice20"] == 9999
    assert result.loc[30, "MaxPrice20"] < 9999


@pytest.mark.parametrize("column,affected", [
    ("close", ["DailyReturn", "Volatility20", "MA20"]),
    ("high", ["MaxPrice20", "MaxDrawdown"]),
    ("open", ["GR"]),
])
def test_missing_values_propagate_without_filling(column, affected):
    raw = history(tokens=("BTC",))
    raw.loc[30, column] = np.nan
    result = c.add_features(raw)
    for feature in affected:
        assert pd.isna(result.loc[30, feature])
    if column == "close":
        assert pd.isna(result.loc[31, "DailyReturn"])
        assert result.loc[30:50, "Volatility20"].isna().all()
        assert pd.notna(result.loc[51, "Volatility20"])


def test_missing_day_preserves_calendar_windows_and_target_date():
    raw = history(tokens=("BTC",))
    missing_day = raw.loc[40, "date"]
    result = c.build_dataset(raw.drop(index=40)).set_index("date")
    assert len(result) == len(raw)
    assert pd.isna(result.loc[missing_day, "close"])
    assert pd.isna(result.loc[missing_day - pd.Timedelta(days=7), c.TARGET])
    assert result.loc[missing_day:missing_day + pd.Timedelta(days=19), "MA20"].isna().all()
    assert pd.notna(result.loc[missing_day + pd.Timedelta(days=20), "MA20"])
    assert result.loc[missing_day - pd.Timedelta(days=7), "target_date"] == missing_day


@pytest.mark.parametrize("column", c.PRICE_COLUMNS)
def test_zero_prices_become_missing_and_never_infinite(column):
    raw = history(tokens=("BTC",))
    raw.loc[30, column] = 0
    result = c.build_dataset(raw)
    assert pd.isna(result.loc[30, column])
    values = result[c.MODEL_FEATURES + c.OWNED_FEATURES + ["DailyReturn", "TrendScore"]]
    assert not np.isinf(values.to_numpy()).any()


def test_all_zero_prices_and_zero_score_denominator_are_unknown():
    raw = history(tokens=("BTC",))
    raw[c.PRICE_COLUMNS] = 0
    result = c.build_dataset(raw)
    assert result[c.MODEL_FEATURES + c.OWNED_FEATURES].isna().all().all()
    assert result["CurrentTC"].isna().all() and result[c.TARGET].isna().all()
    score = c.trend_score(pd.DataFrame({"MA5": [1], "MA20": [0], "Return20": [0]}))
    assert score.isna().all()


@pytest.mark.parametrize("value", [-1, np.inf, -np.inf, "bad", True, 1 + 2j])
def test_invalid_price_rejected(value):
    raw = history(tokens=("BTC",))
    raw["close"] = raw["close"].astype(object)
    raw.loc[30, "close"] = value
    with pytest.raises(ValueError):
        c.build_dataset(raw)


@pytest.mark.parametrize("problem", ["missing_column", "duplicate_column", "duplicate_day", "bad_date", "missing_date", "intraday", "bad_token", "missing_token", "range", "empty"])
def test_invalid_schema_and_observations_rejected(problem):
    raw = history(tokens=("BTC",))
    if problem == "missing_column": raw = raw.drop(columns="open")
    elif problem == "duplicate_column": raw = pd.concat([raw, raw[["open"]]], axis=1)
    elif problem == "duplicate_day": raw = pd.concat([raw, raw.iloc[[0]]])
    elif problem == "bad_date": raw["date"] = "not a date"
    elif problem == "missing_date": raw.loc[0, "date"] = pd.NaT
    elif problem == "intraday": raw.loc[0, "date"] += pd.Timedelta(hours=1)
    elif problem == "bad_token": raw["token"] = "UNKNOWN"
    elif problem == "missing_token": raw.loc[0, "token"] = None
    elif problem == "range": raw.loc[30, "high"] = 0.01
    elif problem == "empty": raw = raw.iloc[:0]
    with pytest.raises(ValueError): c.build_dataset(raw)


@pytest.mark.parametrize("boundary,below,at,above", [
    (-0.10, "Strong Downtrend", "Downtrend", "Downtrend"),
    (-0.02, "Downtrend", "Sideways", "Sideways"),
    (0.02, "Sideways", "Sideways", "Uptrend"),
    (0.10, "Uptrend", "Uptrend", "Strong Uptrend"),
])
def test_exact_class_boundaries_and_adjacent_floats(boundary, below, at, above):
    scores = pd.Series([np.nextafter(boundary, -np.inf), boundary, np.nextafter(boundary, np.inf)])
    assert c.classify_trend(scores).tolist() == [below, at, above]


def test_all_classes_and_missing_scores():
    scores = pd.Series([-0.5, -0.05, 0, 0.05, 0.5, np.nan, np.inf, -np.inf])
    result = c.classify_trend(scores)
    assert result.iloc[:5].tolist() == c.CLASS_LABELS
    assert result.iloc[5:].isna().all()


def test_all_targets_match_exact_calendar_date_within_token():
    result = c.build_dataset(history().sample(frac=1, random_state=42))
    for _, g in result.groupby("token"):
        expected = g.set_index("date").CurrentTC.reindex(g.date + pd.Timedelta(days=7))
        assert_series_equal(g[c.TARGET].reset_index(drop=True), expected.reset_index(drop=True), check_names=False)
        assert g[c.TARGET].tail(7).isna().all()
        assert g.target_date.eq(g.date + pd.Timedelta(days=7)).all()
        known = g[c.TARGET].notna()
        assert g.loc[known, "target_class_id"].tolist() == g.loc[known, c.TARGET].map(c.CLASS_TO_ID).tolist()


def test_token_separation_and_input_immutability():
    raw = history().sample(frac=1, random_state=7)
    before = raw.copy(deep=True)
    combined = c.build_dataset(raw)
    assert_frame_equal(raw, before)
    for token in raw.token.unique():
        single = c.build_dataset(raw.loc[raw.token.eq(token)])
        assert_frame_equal(combined.loc[combined.token.eq(token)].reset_index(drop=True), single)


def test_unequal_token_calendars_cannot_borrow_another_tokens_future_label():
    raw = history()
    last_eth = pd.Timestamp("2025-03-01")
    raw = raw.loc[~(raw.token.eq("ETH") & raw.date.gt(last_eth))]
    result = c.build_dataset(raw)
    eth = result.loc[result.token.eq("ETH")]
    btc = result.loc[result.token.eq("BTC")]
    assert eth.date.max() == last_eth
    assert eth[c.TARGET].tail(7).isna().all()
    assert btc.loc[btc.date.eq(last_eth), c.TARGET].notna().all()


def test_target_uses_official_close_derived_indicators_not_other_ohlc_fields():
    raw = history(tokens=("BTC",))
    before = c.build_dataset(raw)
    raw["open"] = raw["close"]
    raw["high"] = raw["close"] * 2
    raw["low"] = raw["close"] / 2
    after = c.build_dataset(raw)
    columns = c.MODEL_FEATURES + ["TrendScore", "CurrentTC", c.TARGET, "target_class_id"]
    assert_frame_equal(before[columns], after[columns])


def test_too_short_history_remains_unlabelled_instead_of_fabricating_features():
    result = c.build_dataset(history(n=10, tokens=("BTC",)))
    assert result["MaxPrice20"].isna().all()
    assert result["CurrentTC"].isna().all()
    assert c.get_supervised_dataset(result).empty


def test_future_prices_cannot_change_current_predictors_or_owned_features():
    raw = history(tokens=("BTC",))
    before = c.build_dataset(raw)
    cutoff = raw.loc[50, "date"]
    changed = raw.copy()
    changed.loc[changed.date.gt(cutoff), c.PRICE_COLUMNS] *= 4
    after = c.build_dataset(changed)
    columns = c.MODEL_FEATURES + c.OWNED_FEATURES + ["DailyReturn", "TrendScore", "CurrentTC"]
    assert_frame_equal(before.loc[before.date.le(cutoff), columns], after.loc[after.date.le(cutoff), columns])
    assert before.loc[50, c.TARGET] != after.loc[50, c.TARGET]
    truncated = c.build_dataset(raw.loc[raw.date.le(cutoff)])
    assert_frame_equal(before.loc[before.date.le(cutoff), columns].reset_index(drop=True), truncated[columns])


def test_bogus_precomputed_inputs_do_not_override_price_history():
    raw = history(tokens=("BTC",))
    expected = c.build_dataset(raw)
    raw[c.MODEL_FEATURES + c.OWNED_FEATURES + ["DailyReturn", "TrendScore"]] = 999
    assert_frame_equal(c.build_dataset(raw)[expected.columns], expected)


def test_complete_data_matches_a_and_b_without_modifying_them():
    raw = history()
    ours = c.add_features(raw).set_index(["token", "date"]).sort_index()
    b = add_peer_features(add_owned_features(raw)).set_index(["token", "date"]).sort_index()
    for col in c.MODEL_FEATURES + ["DailyReturn", "Volatility20", "MaxPrice20", "GR"]:
        np.testing.assert_allclose(ours[col], b[col], equal_nan=True, rtol=1e-12, atol=1e-12)
    for token, g in raw.groupby("token"):
        a = a_features(g).set_index("date")
        for col in ["DailyReturn", "Return20", "Volatility20"]:
            np.testing.assert_allclose(ours.loc[token, col], a[col], equal_nan=True, rtol=1e-12, atol=1e-12)


def test_supervised_filter_retains_only_current_predictors_and_known_targets():
    panel = c.build_dataset(history())
    result = c.get_supervised_dataset(panel)
    assert len(result) == 2 * (90 - 20 - 7)
    assert result[c.MODEL_FEATURES + [c.TARGET, "target_class_id"]].notna().all().all()
    assert not result.duplicated(["date", "token"]).any()


def test_timezone_normalization_and_token_normalization():
    raw = history(tokens=("BTC",))
    expected = c.build_dataset(raw)
    raw["date"] = raw.date.dt.tz_localize("UTC").dt.tz_convert("Australia/Sydney")
    raw["token"] = " btc "
    assert_frame_equal(c.build_dataset(raw), expected)
