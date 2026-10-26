# Student C portable classifier artifacts

The parent `models/` directory contains `student_c_xgboost_tc.json` (native
XGBoost model) and `student_c_metadata.json`. Keep those together with this
directory's `feature_schema.json`, `class_mapping.json` and
`training_sources.json` when preparing the future independent API repository.

The model is the exact development-history refit evaluated on the 2026 Kraken
holdout. No test rows were included in its fit. The fixed schema is MA5, MA20,
Return20 at t, in that order; the forecast category refers to t+7.

```python
import json
from pathlib import Path
import pandas as pd
from xgboost import XGBClassifier

models = Path("models")
schema = json.loads((models / "student_c/feature_schema.json").read_text())
labels = json.loads((models / "student_c/class_mapping.json").read_text())["labels"]
model = XGBClassifier()
model.load_model(models / "student_c_xgboost_tc.json")
# feature_rows is a DataFrame of observed indicators, not future values.
probabilities = model.predict_proba(feature_rows.loc[:, schema["features"]])
predicted_labels = [labels[i] for i in probabilities.argmax(axis=1)]
confidence = probabilities.max(axis=1)
```

This loads without importing the experimentation modules. Use the recorded
XGBoost 3.3.0 and tested dependency versions. Probabilities are uncalibrated;
the model underperforms current-category persistence on held-out macro-F1 and
is particularly weak on Sideways recall. Missing Return20 causes severe
degradation despite native NaN tolerance. These are measured limitations, not
validated production fallback behavior. No API or deployment is included here.
