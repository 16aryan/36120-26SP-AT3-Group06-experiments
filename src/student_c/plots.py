"""Figures derived only from the recorded Student C experiment and source data."""

from pathlib import Path
import os

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".venv/matplotlib-cache"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .features import CLASS_LABELS, MODEL_FEATURES


def generate(root: Path, prepared: dict):
    report = root / "reports/student_c"
    output = root / "reports/figures/student_c"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False})

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    dist = prepared["distributions"]
    main = dist[dist.partition.isin(["train", "val", "test"])]
    pivot = main.pivot(index="label", columns="partition", values="percent").reindex(CLASS_LABELS)
    fig, ax = plt.subplots(figsize=(10, 4))
    pivot[["train", "val", "test"]].plot.bar(ax=ax, rot=15)
    ax.set(title="Target class mix changes over time", ylabel="Percent of rows", xlabel="")
    save(fig, "class_distribution")

    train = prepared["splits"]["train"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for ax, feature in zip(axes, MODEL_FEATURES):
        values = train[feature]
        if feature.startswith("MA"):
            values = np.log10(values)
        ax.hist(values, bins=50, color="#4477aa")
        ax.set(title=feature, xlabel="log10 USD (display only)" if feature.startswith("MA") else "Fraction")
    axes[0].set_ylabel("Training rows")
    save(fig, "training_predictors")

    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.hist(train.TrendScore, bins=100, color="#4477aa", range=(-.5, .5))
    for edge in [-.1, -.02, .02, .1]:
        ax.axvline(edge, color="#cc6677", linestyle="--", linewidth=1)
    ax.set(title="Training TrendScore and exact class boundaries", xlabel="TrendScore (display range -0.5 to 0.5)", ylabel="Rows")
    save(fig, "training_trend_score")

    fig, ax = plt.subplots(figsize=(11, 3.5))
    for y, (name, frame) in enumerate(prepared["splits"].items()):
        ax.plot([frame.date.min(), frame.date.max()], [y, y], linewidth=14, label=name)
    ax.set(yticks=[0, 1, 2], yticklabels=["Train: CoinMarketCap", "Validation: CoinMarketCap", "Test: Kraken"],
           title="Chronological origin-date partitions (labels end seven days later)")
    save(fig, "split_timeline")

    trials = pd.read_csv(report / "optuna_trials.csv")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.plot(trials.number + 1, trials.value, ".", alpha=.6, label="Trial mean CV macro-F1")
    ax.plot(trials.number + 1, trials.value.cummax(), label="Best so far")
    baseline = pd.read_csv(report / "baseline_cv.csv").groupby("model").macro_f1.mean()
    for name, value in baseline.items():
        ax.axhline(value, linestyle="--", label=f"{name} mean CV")
    ax.set(title="Seeded Optuna on five purged training folds", xlabel="Trial", ylabel="Macro-F1")
    ax.legend(fontsize=8)
    save(fig, "optuna_history")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, name in zip(axes, ["validation", "test"]):
        table = pd.read_csv(report / f"{'validation_comparison' if name == 'validation' else 'test_metrics'}.csv", index_col=0)
        table[["macro_f1", "balanced_accuracy", "accuracy"]].plot.barh(ax=ax)
        ax.set(title=f"{name.title()} comparison", xlim=(0, 1), ylabel="")
        ax.legend(fontsize=7)
    save(fig, "model_comparison")

    cm = pd.read_csv(report / "test_confusion_matrix.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    short = [s.replace(" ", "\n", 1) for s in CLASS_LABELS]
    ax.set(xticks=range(5), yticks=range(5), xticklabels=short, yticklabels=short,
           xlabel="Predicted class", ylabel="Actual class", title="Held-out confusion matrix: counts")
    for i in range(5):
        for j in range(5):
            ax.text(j, i, str(cm.iloc[i, j]), ha="center", va="center",
                    color="white" if cm.iloc[i, j] > cm.to_numpy().max() / 2 else "black")
    fig.colorbar(im, ax=ax, label="Rows")
    save(fig, "test_confusion_matrix")

    importance = pd.read_csv(report / "feature_importance.csv", index_col=0).sort_values("normalized_gain")
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh(importance.index, importance.normalized_gain, color="#4477aa")
    ax.set(title="Final XGBoost normalized average split gain", xlabel="Share of split gain", xlim=(0, 1))
    save(fig, "feature_importance")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, name in zip(axes, ["validation", "test"]):
        rel = pd.read_csv(report / f"{name}_reliability.csv").dropna()
        ax.plot([0, 1], [0, 1], "--", color="gray", label="Perfect reliability")
        ax.scatter(rel.mean_confidence, rel.accuracy, s=20 + rel["count"] * .25, color="#4477aa")
        for k, (_, row) in enumerate(rel.iterrows()):
            offset = -14 if row.accuracy > .95 or k % 2 else 10
            ax.annotate(f"n={int(row['count'])}", (row.mean_confidence, row.accuracy), fontsize=7,
                        xytext=(5, offset), textcoords="offset points")
        ax.set(title=f"{name.title()}: raw top-label probabilities", xlabel="Mean predicted confidence",
               ylabel="Observed accuracy", xlim=(0, 1), ylim=(0, 1.04))
    save(fig, "confidence_reliability")

    pred = pd.read_csv(report / "test_predictions.csv", parse_dates=["target_date"])
    fig, axes = plt.subplots(4, 1, figsize=(12, 9), sharex=True)
    for ax, token in zip(axes, ["BTC", "ETH", "SOL", "XLM"]):
        g = pred[pred.token.eq(token)]
        ax.step(g.target_date, g.target_class_id, where="mid", color="black", label="Actual t+7")
        ax.scatter(g.target_date, g.predicted_class_id, s=6, color="#4477aa", label="Forecast")
        ax.set(title=token, yticks=range(5), yticklabels=["Strong down", "Down", "Sideways", "Up", "Strong up"])
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Target date")
    save(fig, "test_forecast_timeline")

    # Overlap before source switch only. Describes source differences, not tuning.
    a, b = prepared["panels"]
    overlap = a.merge(b, on=["token", "date"], suffixes=("_cmc", "_kraken"))
    overlap = overlap.loc[overlap.date.lt(pd.Timestamp("2026-01-01"))].dropna(subset=["CurrentTC_cmc", "CurrentTC_kraken"])
    agreement = overlap.groupby("token").apply(
        lambda g: pd.Series({"rows": len(g), "current_TC_agreement": g.CurrentTC_cmc.eq(g.CurrentTC_kraken).mean(),
                             "median_absolute_score_difference": (g.TrendScore_cmc - g.TrendScore_kraken).abs().median()}),
        include_groups=False)
    agreement.to_csv(report / "source_agreement.csv")
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(agreement.index, agreement.current_TC_agreement, color="#4477aa")
    ax.set(title="CoinMarketCap/Kraken current-TC agreement before 2026", ylabel="Fraction agreeing", ylim=(0, 1))
    save(fig, "source_agreement")
    return sorted(output.glob("*.png"))
