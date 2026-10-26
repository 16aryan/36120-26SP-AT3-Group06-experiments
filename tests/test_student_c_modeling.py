"""Temporal, five-class, probability and portable-model contracts."""

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

from src.student_c import modeling as m
from src.student_c.features import CLASS_LABELS, MODEL_FEATURES


def frame(n=200):
    dates = pd.DatetimeIndex(np.repeat(pd.date_range("2020-01-01", periods=n).to_numpy(), 2))
    ids = np.arange(len(dates)) % 5
    rng = np.random.default_rng(42)
    return pd.DataFrame({"date": dates, "target_date": dates + pd.Timedelta(days=7),
                         "token": np.tile(["BTC", "ETH"], n), "target_class_id": ids,
                         "CurrentTC": np.asarray(CLASS_LABELS)[(ids + 1) % 5],
                         "MA5": rng.uniform(90, 110, len(dates)),
                         "MA20": rng.uniform(90, 110, len(dates)),
                         "Return20": rng.uniform(-.2, .2, len(dates))})


def test_folds_expand_by_date_and_purge_actual_label_dates():
    f = frame().sample(frac=1, random_state=9).reset_index(drop=True)
    last_train = set()
    for tr, va in m.date_folds(f):
        a, b = f.iloc[tr], f.iloc[va]
        assert a.target_date.max() < b.date.min()
        assert set(a.date).isdisjoint(b.date)
        assert last_train.issubset(set(tr))
        assert a.groupby("date").size().eq(2).all()
        assert b.groupby("date").size().eq(2).all()
        last_train = set(tr)
    # Explicit purge also protects irregular future-label timestamps.
    f.loc[0, "target_date"] = pd.Timestamp("2050-01-01")
    assert all(0 not in tr for tr, _ in m.date_folds(f))


def test_missing_classes_stop_without_relabeling():
    f = frame()
    with pytest.raises(ValueError, match="class coverage"):
        m.fit_model(f.loc[f.target_class_id.ne(2)], {"n_estimators": 2})
    assert CLASS_LABELS == ["Strong Downtrend", "Downtrend", "Sideways", "Uptrend", "Strong Uptrend"]


def test_predictor_allowlist_and_fixed_model_contract():
    f = frame()
    f["future_close"] = 999
    assert list(m.predictors(f).columns) == MODEL_FEATURES
    with pytest.raises(ValueError, match="fixed model contract"):
        m.make_model({"objective": "reg:squarederror"})


def test_majority_uses_training_only_and_persistence_current_labels():
    train, test = frame(50), frame(10)
    train["target_class_id"] = 4
    p = m.majority_probabilities(train, test)
    assert (p.argmax(axis=1) == 4).all()
    np.testing.assert_array_equal(m.persistence_probabilities(test).argmax(axis=1),
                                  test.CurrentTC.map({s: i for i, s in enumerate(CLASS_LABELS)}))


def test_probability_metrics_and_reliability_against_perfect_predictions():
    f = frame(10)
    p = np.eye(5)[f.target_class_id]
    report = m.metrics(f, p)
    assert report["macro_f1"] == report["accuracy"] == report["balanced_accuracy"] == 1
    assert report["multiclass_brier"] == 0
    table, ece = m.reliability(f, p)
    assert ece == 0 and table["count"].sum() == len(f)
    assert np.trace(m.confusion(f, p)) == len(f)
    assert list(m.per_class_report(f, p).index) == CLASS_LABELS


@pytest.mark.parametrize("bad", [np.full((10, 5), np.nan), np.ones((10, 5)), np.ones((10, 4))])
def test_invalid_probability_shapes_or_values_rejected(bad):
    class Dummy:
        def predict_proba(self, X): return bad
    with pytest.raises(ValueError): m.probabilities(Dummy(), frame(5))


def test_native_json_roundtrip_and_all_peer_outage_patterns(tmp_path):
    f = frame(30)
    model = m.fit_model(f, {"n_estimators": 3, "max_depth": 2})
    p = m.probabilities(model, f)
    model.save_model(tmp_path / "model.json")
    restored = xgb.XGBClassifier()
    restored.load_model(tmp_path / "model.json")
    np.testing.assert_allclose(m.probabilities(restored, f), p, rtol=0, atol=1e-7)
    for cols in m.OUTAGES.values():
        missing = f.copy()
        missing[cols] = np.nan
        assert m.probabilities(restored, missing).shape == (len(f), 5)
    assert set(m.gain_importance(model)) == set(MODEL_FEATURES)


def test_study_rejects_leaking_folds_before_any_fit():
    from src.student_c.train import run_study
    f = frame(30)
    with pytest.raises(ValueError, match="CV label overlap"):
        run_study(f, [(np.arange(20), np.arange(10, 30))], n_trials=1)
