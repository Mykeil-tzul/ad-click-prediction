"""Train and evaluate click probability models using chronological holdouts."""

import argparse
import sklearn
import platform
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from data_source import avazu_impressions, synthetic_impressions

ROOT = Path(__file__).resolve().parent


def features(frame):
    raw = frame.drop(columns=["timestamp", "click"]).copy()
    raw["hour_of_day"] = frame["timestamp"].dt.hour
    raw["day_of_week"] = frame["timestamp"].dt.dayofweek
    # Treat encoded IDs as labels and preserve an explicit missing category.
    return raw.astype("string").fillna("(missing)").astype(str)


def split_by_date(frame):
    frame = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    day = frame["timestamp"].dt.normalize()
    dates = pd.DatetimeIndex(day.unique()).sort_values()
    if len(dates) < 5:
        raise ValueError("Need at least five UTC dates for a chronological split.")
    holdout_days = max(1, len(dates) // 5)
    train_end, test_start = dates[-2 * holdout_days], dates[-holdout_days]
    return frame[day < train_end], frame[(day >= train_end) & (day < test_start)], frame[day >= test_start]


def scores(y, probability):
    count = max(1, int(np.ceil(len(y) * .10)))
    top = np.argsort(-probability, kind="stable")[:count]
    # A constant score is indistinguishable from random ranking in expectation.
    top_ctr = float(y.mean()) if np.ptp(probability) == 0 else float(y.iloc[top].mean())
    return {"log_loss": log_loss(y, probability, labels=[0, 1]),
            "brier": brier_score_loss(y, probability), "roc_auc": roc_auc_score(y, probability),
            "average_precision": average_precision_score(y, probability),
            "top_decile_ctr": top_ctr, "top_decile_lift": top_ctr / float(y.mean())}


def calibration_plot(y, predictions, path, source):
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="#7d8b92", label="Perfect calibration")
    for name, probability in predictions.items():
        observed, predicted = calibration_curve(y, probability, n_bins=10, strategy="quantile")
        ax.plot(predicted, observed, marker="o", label=name)
    ax.set(xlabel="Average predicted click probability", ylabel="Observed click rate",
           title=f"Click probability calibration · {source}", xlim=(0, 1), ylim=(0, 1))
    # Zoom to the useful range while keeping the reference slope visible.
    upper = min(1, max(.25, max(np.quantile(p, .995) for p in predictions.values()) + .10))
    ax.set(xlim=(0, upper), ylim=(0, upper))
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run(frame, output, source, partitions=None, feature_builder=features, protocol="Chronological UTC-date holdouts"):
    data = partitions if partitions is not None else dict(zip(("train", "validation", "test"), split_by_date(frame)))
    if any(set(part["click"]) != {0, 1} for part in data.values()):
        raise ValueError("Each split must contain both clicked and unclicked impressions.")
    matrices = {name: feature_builder(part) for name, part in data.items()}
    y = {name: part["click"] for name, part in data.items()}
    constant = float(y["train"].mean())
    models = {
        "logistic_regression": make_pipeline(
            OneHotEncoder(handle_unknown="ignore", min_frequency=10),
            LogisticRegression(max_iter=500),
        ),
        "boosted_trees": make_pipeline(
            OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                           min_frequency=10, max_categories=200),
            HistGradientBoostingClassifier(categorical_features=list(range(matrices["train"].shape[1])),
                                           max_iter=140, max_leaf_nodes=15, l2_regularization=2,
                                           early_stopping=False, random_state=42),
        ),
    }
    for stages in models.values():
        stages.fit(matrices["train"], y["train"])

    def predict(split, name):
        if name == "constant_baseline":
            return np.full(len(y[split]), constant)
        return models[name].predict_proba(matrices[split])[:, 1]

    names = ["constant_baseline", *models]
    validation = {name: scores(y["validation"], predict("validation", name)) for name in names}
    selected = min(names, key=lambda name: validation[name]["log_loss"])
    # Choose the winner before measuring test performance. Test comparisons are diagnostic only.
    test_predictions = {name: predict("test", name) for name in names}
    test = {name: scores(y["test"], probability) for name, probability in test_predictions.items()}
    report = {"source": source, "split_protocol": protocol, "versions": {"python":platform.python_version(),"sklearn":sklearn.__version__,"numpy":np.__version__}, "selected_by_validation_log_loss": selected,
              "splits": {name: {"rows": len(part), "ctr": float(y[name].mean()),
                                "start": str(part["timestamp"].min()) if "timestamp" in part else None,
                                "end": str(part["timestamp"].max()) if "timestamp" in part else None} for name, part in data.items()},
              "validation": validation, "test": test}
    if "ad_id" in data["test"]:
        # Paired ad-cluster bootstrap; fitted models remain fixed.
        actual=y["test"].to_numpy()
        def row_loss(probability):
            p=np.clip(probability,1e-12,1-1e-12)
            return -(actual*np.log(p)+(1-actual)*np.log1p(-p))
        delta=row_loss(test_predictions[selected])-row_loss(test_predictions["constant_baseline"])
        grouped=pd.DataFrame({"ad":data["test"].ad_id.to_numpy(),"delta":delta}).groupby("ad").agg(total=("delta","sum"),count=("delta","size"))
        rng=np.random.default_rng(42);samples=[]
        for _ in range(500):
            draw=rng.integers(0,len(grouped),len(grouped))
            samples.append(float(grouped.total.iloc[draw].sum()/grouped['count'].iloc[draw].sum()))
        report["paired_logloss_difference"]={"selected_minus_baseline":float(delta.mean()),"ad_cluster_bootstrap_95":np.quantile(samples,[.025,.975]).tolist(),"replicates":500,"seed":42,"scope":"Conditional on these fitted models and sampled ads; not time drift or model-training uncertainty"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    pd.DataFrame([{"split": split, "model": name, **values}
                  for split in ("validation", "test")
                  for name, values in report[split].items()]).to_csv(output / "model_comparison.csv", index=False)
    calibration_plot(y["test"], test_predictions, output / "calibration.png", source)
    print(json.dumps(report, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--avazu", type=Path, help="Official labeled Avazu train.gz or train.csv")
    parser.add_argument("--per-day", type=int, default=12_000)
    parser.add_argument("--rows", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    if args.per_day < 1 or args.rows < 1:
        parser.error("Row counts must be positive.")
    if args.avazu:
        frame = avazu_impressions(args.avazu, args.per_day, args.seed)
        source = "Avazu historical impressions"
    else:
        frame = synthetic_impressions(args.rows, args.seed)
        source = "Synthetic impressions"
    run(frame, args.output, source)


if __name__ == "__main__":
    main()
