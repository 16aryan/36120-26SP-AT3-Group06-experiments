"""Malhar Bhavik Brahmbhatt (26150110), Group 06: Trend Category.

Stage 1 contains pure feature/target preparation; no model fitting or API calls.
"""

from .features import (
    CLASS_LABELS, HORIZON, MODEL_FEATURES, OWNED_FEATURES,
    build_dataset, classify_trend, get_supervised_dataset,
)

__all__ = [
    "CLASS_LABELS", "HORIZON", "MODEL_FEATURES", "OWNED_FEATURES",
    "build_dataset", "classify_trend", "get_supervised_dataset",
]
