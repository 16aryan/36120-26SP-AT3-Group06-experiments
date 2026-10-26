"""Reproducible source, target, split and class-coverage checks before fitting."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import evaluation_splits, load_sources
from .features import (CLASS_LABELS, HORIZON, MODEL_FEATURES, TARGET,
                       build_dataset, get_supervised_dataset)
from .modeling import class_distribution, date_folds, require_class_coverage


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(root: Path, save: bool = True) -> dict:
    raws = load_sources(root)
    panels = [build_dataset(raw) for raw in raws]
    clean = [get_supervised_dataset(panel) for panel in panels]
    splits = evaluation_splits(*clean)
    folds = date_folds(splits["train"])
    distributions, partitions, quality = [], [], []

    def audit(name, frame):
        require_class_coverage(frame, name)
        distributions.append(class_distribution(frame, name))
        partitions.append({"partition": name, "rows": len(frame), "days": frame.date.nunique(),
                           "start": str(frame.date.min().date()), "end": str(frame.date.max().date()),
                           "last_target": str(frame.target_date.max().date())})

    for name, frame in splits.items():
        audit(name, frame)
    for k, (tr, va) in enumerate(folds, 1):
        audit(f"fold{k}_train", splits["train"].iloc[tr])
        audit(f"fold{k}_val", splits["train"].iloc[va])
    for name, raw, panel, ds in zip(["coinmarketcap", "kraken"], raws, panels, clean):
        if panel.duplicated(["date", "token"]).any():
            raise ValueError("STOP: duplicate panel keys")
        if not np.isfinite(ds[MODEL_FEATURES]).all().all():
            raise ValueError("STOP: nonfinite supervised predictors")
        for token, g in panel.groupby("token"):
            expected = g.set_index("date").CurrentTC.reindex(g.date + pd.Timedelta(days=HORIZON))
            pd.testing.assert_series_equal(g[TARGET].reset_index(drop=True),
                                           expected.reset_index(drop=True), check_names=False)
            rr = raw.loc[raw.token.eq(token)]
            quality.append({"source": name, "token": token, "raw_rows": len(rr),
                            "calendar_rows": len(g), "inserted_days": len(g) - len(rr),
                            "missing_close": int(g.close.isna().sum()),
                            "missing_predictor_rows": int(g[MODEL_FEATURES].isna().any(axis=1).sum()),
                            "missing_target_rows": int(g[TARGET].isna().sum()),
                            "supervised_rows": int(ds.token.eq(token).sum()),
                            "start": str(g.date.min().date()), "end": str(g.date.max().date())})
    source_files = sorted((root / "data/raw/coinmarketcap").glob("*/*.csv"))
    source_files += [root / "data/raw/student_b/kraken_ohlcv_daily.csv"]
    provenance = {str(p.relative_to(root)).replace("\\", "/"): sha256(p) for p in source_files}
    result = {"splits": splits, "folds": folds, "panels": panels,
              "provided_supervised": clean[0], "raws": raws,
              "partitions": pd.DataFrame(partitions),
              "distributions": pd.concat(distributions, ignore_index=True),
              "quality": pd.DataFrame(quality), "source_hashes": provenance}
    if save:
        out = root / "reports/student_c"
        out.mkdir(parents=True, exist_ok=True)
        for key, file in [("partitions", "preflight_partitions.csv"),
                          ("distributions", "preflight_class_distribution.csv"),
                          ("quality", "preflight_data_quality.csv")]:
            result[key].to_csv(out / file, index=False)
        (out / "source_hashes.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return result
