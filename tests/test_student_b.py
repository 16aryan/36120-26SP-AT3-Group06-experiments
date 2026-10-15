"""Unit tests for the Student B (Market Risk Index) package. Run: pytest tests -q"""

import numpy as np
import pandas as pd
import pytest

from src.student_b import data as bdata
from src.student_b import features as bfeat
from src.student_b import modeling as bm


def make_ohlcv(n=60, tokens=("BTC", "ETH"), seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for i, tok in enumerate(tokens):
        close = 100 * (i + 1) * np.cumprod(1 + rng.normal(0, 0.03, n))
        open_ = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, 0.001, n))
        frames.append(
            pd.DataFrame(
                {
                    "date": pd.date_range("2025-01-01", periods=n, freq="D"),
                    "token": tok,
                    "open": open_,
                    "high": np.maximum(open_, close) * 1.01,
                    "low": np.minimum(open_, close) * 0.99,
                    "close": close,
                    "volume": rng.uniform(1, 2, n),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def ds():
    return bfeat.build_dataset(make_ohlcv())


def test_owned_features_match_definitions(ds):
    g = ds[ds.token == "BTC"].reset_index(drop=True)
    t = 30
    assert g.MA5[t] == pytest.approx(g.close[t - 4 : t + 1].mean())
    assert g.MA20[t] == pytest.approx(g.close[t - 19 : t + 1].mean())
    assert g.TrendStrength[t] == pytest.approx(g.MA5[t] / g.MA20[t] - 1)
    assert g.MA20[:19].isna().all()


def test_peer_features_match_definitions(ds):
    g = ds[ds.token == "ETH"].reset_index(drop=True)
    t = 40
    daily = g.close / g.close.shift() - 1
    assert g.Return20[t] == pytest.approx(g.close[t] / g.close[t - 20] - 1)
    assert g.Volatility20[t] == pytest.approx(daily[t - 19 : t + 1].std(ddof=1))
    assert g.MaxPrice20[t] == pytest.approx(g.high[t - 19 : t + 1].max())
    gaps = (g.open - g.close.shift()).abs() / g.close.shift()
    assert g.GR[t] == pytest.approx(gaps[t - 19 : t + 1].mean())


def test_mri_formula_and_clipping():
    comp = bfeat.mri_components(
        return20=[-0.15, 0.10, -0.60], volatility20=[0.05, 0.02, 0.25],
        max_price20=[110.0, 100.0, 200.0], close=[99.0, 100.0, 60.0], gr=[0.01, 0.0, 0.5],
    )
    dr = 11 / 110
    expected0 = 100 * (0.4 * 0.5 + 0.3 * dr / 0.4 + 0.2 * 0.5 + 0.1 * 0.1)
    assert comp.MRI[0] == pytest.approx(expected0)
    assert comp.MRI[1] == pytest.approx(100 * 0.4 * 0.2)  # no drawdown, positive return
    assert comp.MRI[2] == pytest.approx(100.0)  # every component capped at 1
    assert comp.loc[2, ["VRN", "DRN", "RRN", "GRN"]].eq(1.0).all()


def test_missing_input_propagates_nan():
    comp = bfeat.mri_components(np.nan, 0.05, 100.0, 95.0, 0.0)
    assert np.isnan(comp.MRI[0]) and not np.isnan(comp.VRN[0])


def test_target_is_mri_seven_days_later(ds):
    g = ds[ds.token == "BTC"].set_index("date")
    t = g.index[30]
    assert g.loc[t, "target_MRI"] == pytest.approx(g.loc[t + pd.Timedelta(days=7), "MRI"])
    assert g["target_MRI"].iloc[-7:].isna().all()


def test_carry_mri_uses_only_last_13_days(ds):
    g = ds[ds.token == "ETH"].reset_index(drop=True)
    t = 45
    window = slice(t - 12, t + 1)
    daily = g.close / g.close.shift() - 1
    assert g.Volatility13[t] == pytest.approx(daily[window].std(ddof=1))
    assert g.Return13[t] == pytest.approx(g.close[t] / g.close[t - 13] - 1)
    max13 = g.high[window].max()
    assert g.Drawdown13[t] == pytest.approx((max13 - g.close[t]) / max13)


def test_drop_incomplete_candle():
    df = make_ohlcv(5, tokens=("BTC",))
    now = df.date.iloc[-1] + pd.Timedelta(hours=6)
    assert bdata.drop_incomplete_candle(df, now=now).date.max() == df.date.iloc[-2]


def test_date_split_has_embargo_and_no_overlap():
    dates = pd.Series(np.repeat(pd.date_range("2025-01-01", periods=200), 3))
    tr, va, te = bm.date_split(dates)
    assert not (tr & va).any() and not (va & te).any()
    assert (dates[va].min() - dates[tr].max()).days > bfeat.HORIZON
    assert (dates[te].min() - dates[va].max()).days > bfeat.HORIZON


def test_date_folds_are_expanding_and_embargoed():
    dates = pd.Series(np.repeat(pd.date_range("2025-01-01", periods=120), 2))
    for tr_idx, va_idx in bm.date_folds(dates):
        assert (dates[va_idx].min() - dates[tr_idx].max()).days > bfeat.HORIZON


def test_outage_mask_blanks_peer_inputs_but_keeps_carry(ds):
    rows = ds.dropna(subset=bfeat.MODEL_FEATURES).head(10)
    masked = bm.mask_peer_inputs(rows, bm.PEER_OUTAGES["student_c_down"])
    assert masked[["Volatility20", "MaxPrice20", "GR", "DrawdownRisk", "CurrentMRI"]].isna().all().all()
    assert masked["Return20"].notna().all()
    assert masked[bfeat.CARRY_FEATURES].notna().all().all()


def test_augmentation_adds_masked_rows(ds):
    rows = ds.dropna(subset=bfeat.MODEL_FEATURES)
    aug = bm.augment_with_outages(rows, frac=0.2)
    assert len(aug) == len(rows) + 3 * int(len(rows) * 0.2)
    assert aug["Return20"].isna().sum() == 2 * int(len(rows) * 0.2)


def test_risk_band_edges():
    assert list(bfeat.risk_band([0, 19.9, 20, 39.9, 40, 60, 100])) == [
        "Low", "Low", "Moderate", "Moderate", "High", "Extreme", "Extreme"
    ]
    assert bfeat.risk_band(45.0) == "High"


def test_prediction_is_anchor_plus_correction_and_clipped():
    class Const:
        def predict(self, X):
            return np.full(len(X), 5.0)

    frame = pd.DataFrame({"x": [0, 0, 0], "CarryMRI": [10.0, 97.0, -20.0]})
    assert list(bm.predict_mri(Const(), frame, ["x"])) == [15.0, 100.0, 0.0]


# ----------------------------------------------------------------------------- provided dataset and source split
def _write_cmc(path, rows):
    header = "timeOpen;timeClose;timeHigh;timeLow;name;open;high;low;close;volume;marketCap;timestamp\n"
    lines = [f'"{d}T00:00:00.000Z";"{d}T23:59:59.999Z";"x";"x";"1";{c};{c * 1.01};{c * 0.99};{c};10;100;"x"' for d, c in rows]
    path.write_text("﻿" + header + "\n".join(lines[::-1]), encoding="utf-8")


def test_load_provided_dataset_skips_empty_and_dedupes(tmp_path):
    (tmp_path / "BTC").mkdir()
    _write_cmc(tmp_path / "BTC" / "a.csv", [("2025-01-01", 1.0), ("2025-01-02", 2.0)])
    _write_cmc(tmp_path / "BTC" / "b.csv", [("2025-01-02", 2.0), ("2025-01-03", 3.0)])
    (tmp_path / "BTC" / "empty.csv").write_text("﻿\n")
    df = bdata.load_provided_dataset(tmp_path)
    assert list(df["close"]) == [1.0, 2.0, 3.0] and set(df["token"]) == {"BTC"}
    assert df["date"].is_monotonic_increasing


def test_reindex_daily_exposes_gaps(tmp_path):
    df = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-01-04"]), "token": "XLM", "close": [1.0, 2.0]})
    out = bdata.reindex_daily(df)
    assert len(out) == 4 and out["close"].isna().sum() == 2


def test_source_split_has_embargo_and_no_leakage():
    from src.student_b import train as btrain

    def fake(start, end):
        dates = pd.date_range(start, end, freq="D")
        return pd.DataFrame({"date": dates, "target_date": dates + pd.Timedelta(days=7), "token": "BTC"})

    sp = btrain.evaluation_splits(fake("2020-01-01", "2025-12-24"), fake("2024-10-20", "2026-10-02"))
    assert sp["development"]["target_date"].max() < btrain.SOURCE_SWITCH
    assert (sp["test"]["date"].min() - sp["development"]["target_date"].max()).days >= 7
    assert (sp["val"]["date"].min() - sp["train"]["target_date"].max()).days >= 1
