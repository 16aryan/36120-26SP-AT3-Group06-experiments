"""Offline real-source integration and provisional temporal boundary checks."""

from pathlib import Path

import pandas as pd
import pytest

from src.student_c.data import evaluation_splits, load_sources
from src.student_c.features import HORIZON, MODEL_FEATURES, TARGET, build_dataset, get_supervised_dataset

ROOT = Path(__file__).resolve().parents[1]


def test_missing_sources_fail_without_network_or_writes(tmp_path):
    with pytest.raises(FileNotFoundError): load_sources(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_committed_sources_build_and_preserve_calendar_alignment():
    provided, kraken = load_sources(ROOT)
    panels = [build_dataset(raw) for raw in [provided, kraken]]
    clean = [get_supervised_dataset(panel) for panel in panels]
    splits = evaluation_splits(*clean)
    assert set(splits) == {"train", "val", "test"}
    for panel, ds in zip(panels, clean):
        assert panel.target_date.eq(panel.date + pd.Timedelta(days=HORIZON)).all()
        assert ds[MODEL_FEATURES + [TARGET]].notna().all().all()
        assert not ds.duplicated(["token", "date"]).any()
    assert splits["train"].target_date.max() < splits["val"].date.min()
    assert splits["val"].target_date.max() < splits["test"].date.min()
    for left, right in [("train", "val"), ("val", "test"), ("train", "test")]:
        assert set(splits[left].date).isdisjoint(splits[right].date)
    assert set(splits["test"].token) == set(kraken.token)
    # B's snapshot is loaded read-only, with no snapshot refresh fallback.
    assert len(kraken) == 5760


def test_split_rejects_missing_or_misaligned_labels():
    def fake(start, end):
        dates = pd.date_range(start, end)
        return pd.DataFrame({"date": dates, "target_date": dates + pd.Timedelta(days=7),
                             "MA5": 1., "MA20": 1., "Return20": 0., TARGET: "Sideways", "token": "BTC"})
    provided = fake("2023-01-01", "2025-12-24")
    kraken = fake("2026-01-01", "2026-02-01")
    provided.loc[0, "target_date"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="seven calendar days"): evaluation_splits(provided, kraken)
    with pytest.raises(ValueError, match="Empty"): evaluation_splits(provided.iloc[:0], kraken)
