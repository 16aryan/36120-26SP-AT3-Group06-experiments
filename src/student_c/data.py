"""Offline source reuse and embargoed datasets; no model training in this module."""

from pathlib import Path

import pandas as pd

from src.student_b.data import load_provided_dataset
from .features import HORIZON, MODEL_FEATURES, TARGET


def load_sources(project_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reuse B's historical loader and fixed Kraken snapshot, never fetch or write.

    Missing inputs fail explicitly rather than changing an experiment's dates.
    """
    root = Path(project_root)
    provided = root / "data/raw/coinmarketcap"
    snapshot = root / "data/raw/student_b/kraken_ohlcv_daily.csv"
    if not provided.is_dir() or not any(provided.glob("*/*.csv")) or not snapshot.is_file():
        raise FileNotFoundError("Expected committed CoinMarketCap history and Student B Kraken snapshot")
    return load_provided_dataset(provided), pd.read_csv(snapshot, parse_dates=["date"])


def evaluation_splits(provided: pd.DataFrame, kraken: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Stage 2 boundaries matching B's dates, fixed before optimization.

    All labels in development precede 2026. Validation starts 2024-04-30;
    training targets strictly precede it. Kraken test starts 2026-01-08.
    No source stitching inside rolling windows and no random/token-row splits.
    """
    val_start = pd.Timestamp("2024-04-30")
    switch = pd.Timestamp("2026-01-01")
    dev = provided.loc[provided["target_date"].lt(switch)]
    splits = {
        "train": dev.loc[dev["target_date"].lt(val_start)],
        "val": dev.loc[dev["date"].ge(val_start)],
        "test": kraken.loc[kraken["date"].ge(switch + pd.Timedelta(days=HORIZON))],
    }
    for name, frame in splits.items():
        if frame.empty:
            raise ValueError(f"Empty {name} partition; check source coverage")
        if frame[MODEL_FEATURES + [TARGET]].isna().any().any():
            raise ValueError("Pass supervised datasets with known predictors/targets")
        if not frame["target_date"].eq(frame["date"] + pd.Timedelta(days=HORIZON)).all():
            raise ValueError("Targets must be seven calendar days ahead")
    for left, right in [("train", "val"), ("val", "test")]:
        if splits[left]["target_date"].max() >= splits[right]["date"].min():
            raise ValueError("Training/validation labels overlap the next partition")
    return {name: frame.sort_values(["date", "token"]).reset_index(drop=True)
            for name, frame in splits.items()}
