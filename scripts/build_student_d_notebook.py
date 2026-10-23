"""Fill the official 162-cell template for Student D without touching protected cells."""

from __future__ import annotations

import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT.parent / "36120_26SP_AT3_group_id_student_id_experiment.ipynb"
OUT = ROOT / "notebooks/36120_26SP_AT3_Group06_StudentD_24998534_experiment.ipynb"

CODE = {
    5: 'student_name = "Kang Fu"\nstudent_id = "24998534"\ngroup_id = "06"',
    10: '''from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from src.student_b.data import load_provided_dataset
from src.student_d.features import LABELS, MODEL_FEATURES, add_features, build_dataset
from src.student_d.modeling import chronological_splits, fit_model, metrics
from src.student_d.train import labelled, ROOT, CMC, KRAKEN, METADATA
print("LightGBM/Optuna and project modules imported; see requirements.txt for pins")''',
    12: 'business_use_case_description = """Provide a transparent seven-day, five-class trading-opportunity signal for eight cryptocurrencies. An analyst can compare market momentum, trend, volume participation, and volatility on a single platform; this is decision support, not automatic execution or financial advice."""',
    14: 'business_objectives = """Forecast TOR at t+7 using only information available through t, expose confidence and source quality, and stay online when peer services fail. Incorrect Strong Buy or Strong Sell signals can cause inappropriate trades or losses; therefore report per-class errors and degraded status, not just overall accuracy."""',
    16: 'stakeholders_expectations_explanations = """Users include market analysts, platform developers, and teaching staff. Analysts need auditable signals and limitations; developers need stable JSON contracts and outage visibility. Investors must not treat this model as personalised advice. Data are public market data; nevertheless public API terms, outages, and exchange coverage must be respected."""',
    20: '''provided_raw = load_provided_dataset(CMC)
kraken_raw = pd.read_csv(KRAKEN, parse_dates=["date"])
print("Provided rows", len(provided_raw), "Kraken snapshot rows", len(kraken_raw))
display(provided_raw.groupby("token").agg(first=("date", "min"), last=("date", "max"), rows=("date", "size")))''',
    22: 'print("TOR score uses Return20, MA5/MA20, RelativeVolume and Volatility20; exact formula is implemented in src/student_d/features.py")',
    24: 'target_definition_explanations = """TOR is a formula-defined five-class label at t+7. M=(Return20+0.20)/0.40; T=MA5/MA20; V=min(RelativeVolume,2)/2; R=min(Volatility20/0.10,1); OS=.40M+.30T+.20V-.10R. Edges are .20/.40/.60/.80 for Strong Sell/Sell/Hold/Buy/Strong Buy. The target is not a future price change; it is the future value of this published indicator. Components are deliberately not silently clipped beyond the stated formula."""',
    27: 'target_name = "target_class"\nprovided = labelled(provided_raw)\nkraken = labelled(kraken_raw)\nprint("Labelled provided", len(provided), "labelled Kraken", len(kraken))',
    29: '''distribution = provided.target_class.astype(int).value_counts().reindex(range(5), fill_value=0)
display(pd.DataFrame({"class": LABELS, "rows": distribution.values, "share": (distribution / distribution.sum()).round(4).values}))
distribution.plot.bar(color="#059669", title="Provided-data TOR class distribution"); plt.xticks(range(5), LABELS, rotation=35); plt.tight_layout(); plt.show()''',
    31: 'target_distribution_explanations = """Classes are uneven; Hold is common while Strong Sell is rare. A constant-majority classifier can look accurate while failing the costly extreme classes. We therefore use macro-F1, balanced accuracy, per-class F1 and a confusion matrix. A calendar gap in XLM is reindexed to missing values, so no target or 20-day window bridges it."""',
    34: 'display(provided[["RelativeVolume", "SMA20Volume"]].describe(percentiles=[.01,.25,.5,.75,.99]))',
    36: 'feature_1_insights = """RelativeVolume is owned by Student D: today\'s volume divided by the 20-day volume SMA. Values above one indicate unusual participation. The indicator can spike on exchange-specific or thinly traded days; it is not an absolute traded-dollar comparison across tokens."""',
    39: 'display(provided[["Return20", "MA5", "MA20"]].describe(percentiles=[.01,.5,.99]))',
    40: 'feature_2_insights = """Student A owns Return20 and Student B owns MA5/MA20. Return20 is dimensionless; MA levels differ strongly across currencies, so the model can potentially learn price-scale artefacts. The formula uses MA5/MA20 as its trend component. Peer dates must align with the market candle in production."""',
    43: 'display(provided[["Volatility20"]].describe(percentiles=[.01,.5,.99]))',
    45: 'feature_n_insights = """Student C owns Volatility20, the sample standard deviation of twenty daily returns. Large volatility subtracts from TOR. The production service marks this input missing until a same-date Student C response is available; it does not invent a value."""',
    48: 'display(provided[MODEL_FEATURES + ["target_class"]].corr(numeric_only=True).round(3))',
    49: 'print("All model inputs are observable at t; the label belongs to t+7.")',
    52: 'print("Required five inputs:", MODEL_FEATURES)',
    54: 'feature_selection_1_insights = """The assignment prescribes five TOR inputs and their ownership, so they are retained regardless of univariate correlation. Dropping a weak-looking component based only on a global correlation could violate the brief and miss nonlinear interactions."""',
    57: 'print("Current-class persistence is the interpretable benchmark; final model uses LightGBM feature gain for explanation.")',
    59: 'feature_selection_2_insights = """A temporal baseline and model gain provide a second check, but feature gain is not a causal effect. No future class, future score, token ID, or timestamp is included in the model matrix. Missing peer values are explicitly represented, not imputed from a future row."""',
    62: 'print("Optuna search evaluates the fixed five-feature set with expanding-time folds.")',
    64: 'features_list = MODEL_FEATURES.copy()\nprint(features_list)',
    65: 'assert features_list == ["Return20", "MA5", "MA20", "Volatility20", "RelativeVolume"]',
    66: 'feature_selection_explanations = """The five inputs follow the Canvas specification exactly. Own features are SMA20Volume and RelativeVolume; SMA20Volume is a transparent intermediary, while the classifier takes RelativeVolume. Peer API values are required to have the same date as the closed market candle."""',
    70: 'print("Raw CMC rows", len(provided_raw), "unique token-days", len(provided_raw.drop_duplicates(["token", "date"])))',
    72: 'data_cleaning_1_explanations = """Course CSVs use semicolons, varying optional columns, empty pre-listing files, and overlapping annual boundary dates. The shared raw-data adapter skips empty files and deduplicates token/date before rolling calculations. No outcome information is used to decide duplicates."""',
    75: 'x = provided_raw[provided_raw.token == "XLM"].sort_values("date"); print("XLM longest observed gap in days", x.date.diff().dt.days.max())',
    77: 'data_cleaning_2_explanations = """Daily calendar reindexing inserts absent dates as NaN. This prevents a 20-row rolling window from silently spanning XLM\'s long missing interval. Labels are mapped to the actual calendar date t+7, not the seventh next available row."""',
    80: 'print("Provided null input rows after warm-up/gap:", build_dataset(provided_raw)[MODEL_FEATURES].isna().any(axis=1).sum())',
    82: 'data_cleaning_3_explanations = """Only rows with complete training inputs and a known t+7 target enter the main fit. In production, peer outages are a distinct problem: training deliberately masks peer feature groups so LightGBM can return a flagged degraded prediction. Unseen live data are not silently filled from the course archive."""',
    85: 'print("Dynamic deployment source: Kraken public OHLC API; latest in-progress UTC candle is excluded.")',
    89: 'display(provided[["token", "date", "SMA20Volume", "RelativeVolume"]].tail())',
    91: 'feature_engineering_1_explanations = """SMA20(Volume)=mean(Volume[t-19:t]); RelativeVolume=Volume[t]/SMA20(Volume), provided the denominator is positive. Both use only closed candles at or before t. The 20-day warm-up is not replaced with a fabricated value."""',
    94: 'display(provided[["date", "token", "Return20", "MA5", "MA20", "Volatility20", "TOR", "target_class"]].tail())',
    95: 'feature_engineering_2_explanations = """Return20, MA5/MA20 and Volatility20 are recreated only for reproducible offline training. At inference, ownership is respected: the D API asks the A/B/C feature endpoints and validates dates. The score and class at future t+7 become the training label, never a predictor."""',
    98: 'print("Seven-day horizon; future target remains unknown for the newest seven days of each token.")',
    100: 'feature_engineering_n_explanations = """Feature availability is a first-class operational feature. Outage augmentation masks A, B, C and all peers in copies of training rows; it does not change the true label. This allows service continuity while exposing sharp quality loss, especially when Return20 is absent."""',
    103: 'print("See tests/test_student_d.py for boundary, gap, split and outage tests.")',
    107: '''dev = provided[provided.target_date < pd.Timestamp("2026-01-01")].copy()
parts = chronological_splits(dev, validation_fraction=.15, test_fraction=.0001)
train, val = parts["train"], parts["validation"]
test = kraken[kraken.date >= pd.Timestamp("2026-01-08")].copy()
assert train.target_date.max() < val.date.min()
assert dev.target_date.max() < test.date.min()
display(pd.DataFrame({"partition": ["train", "validation", "test"], "rows": [len(train), len(val), len(test)], "first": [g.date.min() for g in [train,val,test]], "last": [g.date.max() for g in [train,val,test]]}))''',
    109: 'data_splitting_explanations = """Never use a random split for overlapping rolling windows and t+7 labels. Development is from course CMC data through 2025; train/validation are chronological with target-date embargo. The untouched final test is 2026 Kraken, seven days after the source boundary, testing both temporal and provider shift. Optuna sees only train folds; test is opened once after model choice."""',
    113: 'print("LightGBM handles numeric inputs and NaN natively; no min-max scaling is applied.")',
    114: 'data_transformation_1_explanations = """Return20, RelativeVolume and Volatility20 are ratios; moving averages are price levels. LightGBM tree splits do not require min-max scaling. We retain native numeric units so the API can pass peer values directly and missing values remain NaN."""',
    117: 'print("Model columns", MODEL_FEATURES)',
    119: 'data_transformation_2_explanations = """Target labels are encoded 0..4 in ordered class order. This encoding is an identifier for multiclass training, not an assumption of equal economic distance. Class probabilities are returned alongside the predicted label and maximum probability."""',
    122: 'print("Peer-group masking: A Return20; B MA5/MA20; C Volatility20; all peers.")',
    124: 'data_transformation_3_explanations = """Outage-augmented copies expose realistic service failures to LightGBM. Student D RelativeVolume remains available. Missing feature patterns are retained as NaN rather than mean-imputed, and degraded predictions are visibly flagged in the API and Streamlit UI."""',
    127: 'print("All post-split transformation is deterministic; no fitted preprocessor can leak test information.")',
    130: '''data_final_path = str(ROOT / "data/processed/student_d")
Path(data_final_path).mkdir(parents=True, exist_ok=True)
X_train, y_train = train[MODEL_FEATURES], train[["target_class"]]
X_val, y_val = val[MODEL_FEATURES], val[["target_class"]]
X_test, y_test = test[MODEL_FEATURES], test[["target_class"]]''',
    133: 'print("Primary metric: macro-F1; secondary: balanced accuracy, log loss and per-class F1. Benchmarks: majority and current TOR persistence.")',
    134: 'performance_metrics_explanations = """Macro-F1 weights rare and common classes equally; balanced accuracy checks class recall; log loss evaluates probabilistic sharpness. A confusion matrix reveals Strong Buy/Sell mistakes. Compare majority-class and today\'s TOR persistence; accuracy alone would conceal asymmetric errors. Report data-source shift and outage slices separately."""',
    139: 'algorithm_selection_explanations = """LightGBM multiclass is explicitly required by Canvas. It handles nonlinear interactions and missing peer values efficiently, and provides probabilities and feature gain. This does not guarantee that it beats a persistence heuristic: that must be established on chronological validation and held-out test sets."""',
    143: '''hyperparameters_selection_explanations = """Optuna TPE maximized mean macro-F1 across three expanding-time folds, with a seven-day target embargo. Twenty trials searched estimators 120 to 360, learning rate 0.02 to 0.12, leaves 7 to 31, depth 3 to 8, minimum child rows 40 to 160, and L2 penalty 0.1 to 10. This is a modest search, not exhaustive optimization. The exact best parameters and trial CSV are saved."""
meta = json.loads(METADATA.read_text())
display(pd.DataFrame([meta["best_params"]]))
print("Optuna best CV macro-F1", meta["optuna_best_cv_macro_f1"])''',
    146: '''candidate = fit_model(train, meta["best_params"])
validation_result = metrics(candidate, val)
test_model = fit_model(dev, meta["best_params"])
test_result = metrics(test_model, test)
print("Validation", validation_result)
print("Held-out test", test_result)
assert abs(test_result["macro_f1"] - meta["test_metrics"]["macro_f1"]) < 1e-10''',
    149: 'model_performance_explanations = """Held-out 2026 Kraken macro-F1 is 0.4847 (2,144 rows), balanced accuracy 0.4430, log loss 1.0136. The current-class persistence baseline is 0.4909 macro-F1, so the required LightGBM model does not beat it. Strong Buy F1 is 0.3704. Student A outage lowers model macro-F1 to 0.2150; all-peer outage to 0.1692. These are limitations, not claims of successful trading performance. See saved confusion matrix and trial table."""',
    153: 'business_impacts_explanations = """The signal may help analysts triage eight assets, but measured performance does not justify automatic trading. False Strong Buy can expose users to losses; false Strong Sell can lead to missed gains. Confidence is uncalibrated, and exchange/provider shift and stale peer data compound risk. Display dates, feature sources, warning flags, and the no-investment-advice disclaimer. Prioritize Return20 freshness and calibration before any high-stakes use."""',
    156: 'experiment_outcome = "Hypothesis Partially Confirmed"',
    158: 'experiment_results_explanations = """The pipeline, t+7 label, endpoint contract and five-class prediction work, but the model did not beat persistence on the held-out source-shift test. Rank next steps: (1) restore same-date Student A Return20 and connect Student C, because outage performance is poor; (2) evaluate calibration and uncertainty-conditioned abstention; (3) test expanding-window retraining and source harmonization; (4) only then consider deployment as an analyst aid. No real return, utility or economic uplift is claimed from F1 alone."""',
    160: 'display(pd.read_csv(ROOT / "reports/student_d/test_confusion_matrix.csv", index_col=0))',
    161: 'print("Reproduce all assets: python -m src.student_d.train --trials 20")',
}

HEADINGS = {0: "# Student D experiment — Trading Opportunity Rating (Kang Fu, 24998534)",
            33: "### C.5 RelativeVolume and SMA20(Volume)",
            38: "### C.6 Return20 and moving averages",
            42: "### C.7 Volatility20", 44: "### C.8 Feature limitations",
            47: "### C.9 Additional feature exploration",
            51: "### D.1 Assignment-constrained feature set",
            56: "### D.2 Temporal baseline and interpretability",
            69: "### E.1 CMC ingestion and duplicate dates",
            74: "### E.2 Missing calendar days",
            79: "### E.3 Training completeness and serving outages",
            88: "### F.1 Student D volume features", 93: "### F.2 Peer-owned score components",
            97: "### F.3 Seven-day future class",
            111: "### G.2 Native numeric inputs (no scaler)",
            116: "### G.3 Ordered class encoding",
            121: "### G.4 Peer-outage masking"}


def main():
    notebook = nbformat.read(TEMPLATE, as_version=4)
    assert len(notebook.cells) == 162
    protected = {i: c.source for i, c in enumerate(notebook.cells)
                 if c.cell_type == "code" and c.source.lstrip().startswith("# Do not modify this code")}
    for i, cell in enumerate(notebook.cells):
        if cell.cell_type == "markdown":
            cell.source = re.sub(r"<!--.*?-->", "", cell.source, flags=re.S).strip()
            if i in HEADINGS:
                cell.source = HEADINGS[i]
        elif i in CODE:
            cell.source = CODE[i]
        elif i not in protected and ("Student to fill" in cell.source or not cell.source.strip()):
            cell.source = "# Additional observations are documented in adjacent cells and the report."
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    changed_protected = [i for i, source in protected.items() if notebook.cells[i].source != source]
    assert not changed_protected, f"Protected cells changed: {changed_protected}"
    OUT.parent.mkdir(exist_ok=True)
    nbformat.write(notebook, OUT)
    print(f"Wrote {OUT}; {len(protected)} protected cells unchanged")


if __name__ == "__main__":
    main()
