"""Run the three final text classifiers: python main.py [--no-cv]."""

import argparse
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import time

import joblib
import matplotlib
import numpy as np

matplotlib.use("Agg")

from src import evaluate, interpret
from src.data_loader import DEFAULT_PATH, TEST_PATH, dataset_summary, load_benchmark
from src.experiments import (METRICS, compare_cross_validation, evaluate_model,
                             plot_capitalization_robustness, run_capitalization_experiments)
from src.features import FeatureExtractor
from src.models import LABELS, make_models

ROOT = Path(__file__).resolve().parent
CASE_STUDY = [
    "17 Things Only People Who Love Coffee Will Understand",
    "You Won't Believe What This Dog Did Next",
    "Which Disney Princess Are You Based On Your Zodiac Sign",
    "Senate Approves Budget Deal After Months of Negotiation",
    "Scientists Discover New Species of Frog in the Amazon",
    "Stocks Fall Sharply as Oil Prices Surge",
]


def main():
    parser = argparse.ArgumentParser(description="Clickbait perceptron pipeline")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--no-cv", action="store_true", help="skip outer validation")
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    results = ROOT / args.output_dir
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    train, test, y_train, y_test, audit = load_benchmark()
    report = {
        "config": vars(args), "provenance": provenance(), "data_audit": audit,
        "dataset": dataset_summary(np.concatenate([train, test]), np.concatenate([y_train, y_test])),
        "protocol": {
            "train_samples": len(train), "test_samples": len(test),
            "validation_scope": "Cleaned training partition only; all preprocessing and calibration stay inside each training fold.",
            "optimization": "A training-only development screen selected log1p of the 32 nonnegative features, ordinary updates, and 30 epochs. Each tuned model fits weights/scaler on 80% and selects its F1 cutoff on 20%; it is never refitted afterward. See results/optimization_search.json.",
            "scope": "Training-cleaned official Webis split, complete test set retained. This is exploratory follow-up on an already-inspected test corpus; subsequent CV also reuses the development population. No independent, publisher-held-out, or current-news claim.",
        },
    }
    print(f"Training: {len(train):,}; test: {len(test):,}; cleanup: {audit}")
    majority = int(np.bincount(y_train).argmax())
    report["majority_baseline"] = evaluate.compute_metrics(y_test, np.full(len(test), majority))

    models = make_models(args.epochs, args.seed)
    curves, comparisons = [], []
    figure_names = {"averaged_perceptron": "confusion_perceptron.png",
                    "tuned_perceptron": "confusion_tuned_perceptron.png",
                    "word_char_logreg": "confusion_word_char.png"}
    for name, model in models.items():
        started = time.perf_counter()
        model.fit(train, y_train)
        elapsed = time.perf_counter() - started
        metrics = evaluate_model(model, test, y_test)
        metrics.update(train_time_s=round(elapsed, 3),
                       n_features=int(model["classifier"].n_features_in_))
        report[name] = metrics
        comparisons.append({"model": LABELS[name], "n_features": metrics["n_features"],
                            **{key: metrics[key] for key in METRICS}})
        print(f"{LABELS[name]}: accuracy={metrics['accuracy']:.4f} "
              f"F1={metrics['f1']:.4f} precision={metrics['precision']:.4f} recall={metrics['recall']:.4f}")
        curves.append((LABELS[name], *evaluate.roc_points(y_test, model.decision_function(test))))
        evaluate.plot_confusion_matrix(metrics["confusion_matrix"],
            str(figs / figure_names[name]), f"Confusion matrix - {LABELS[name]}")
    write_csv(results / "model_comparison.csv", comparisons)

    tuned = models["tuned_perceptron"]
    classifier = tuned["classifier"]
    raw = classifier.raw_decision_function(tuned["features"].transform(test))
    report["threshold_selection"] = {
        **classifier.selection_,
        "zero_cutoff_test": evaluate.compute_metrics(y_test, raw >= 0, raw),
    }
    joblib.dump(tuned, results / "perceptron.joblib")

    reference = models["averaged_perceptron"]["classifier"]
    feature_names = FeatureExtractor().feature_names
    if not args.no_cv:
        cv = compare_cross_validation(train, y_train, epochs=args.epochs,
                                      folds=args.folds, seed=args.seed)
        report["weight_stability"] = interpret.summarize_weight_stability(
            cv.pop("perceptron_fold_weights"), feature_names, reference.w_)
        report["cross_validation"] = cv
        write_csv(results / "weight_stability.csv", report["weight_stability"])
        for name, metrics in cv["models"].items():
            f1 = metrics["f1"]
            print(f"CV {LABELS[name]}: F1={f1['mean']:.4f} +/- {f1['std']:.4f}")
    else:
        (results / "weight_stability.csv").unlink(missing_ok=True)

    robustness = run_capitalization_experiments(models, test, y_test)
    report["capitalization_robustness"] = robustness
    write_csv(results / "capitalization_robustness.csv", [
        {"variant": name, "n_features": variant["n_features"], "condition": condition,
         **{key: metrics[key] for key in (*METRICS, "prediction_changes_vs_original")}}
        for name, variant in robustness["variants"].items()
        for condition, metrics in variant["conditions"].items()
    ])
    plot_capitalization_robustness(robustness, str(figs / "capitalization_robustness.png"))
    evaluate.plot_roc_curves(curves, str(figs / "roc_curves.png"))

    # The named-feature explanations describe the unchanged reference model.
    extractor = FeatureExtractor()
    scaler = models["averaged_perceptron"]["scaler"]
    evaluate.plot_convergence(reference.history_, str(figs / "convergence.png"))
    interpret.plot_feature_weights(reference.w_, feature_names, str(figs / "feature_weights.png"))
    interpret.plot_class_feature_means(extractor.transform(train), y_train,
                                      feature_names, str(figs / "class_feature_means.png"))
    write_csv(results / "feature_weights.csv", [
        {"feature": name, "weight": float(weight)}
        for name, weight in interpret.rank_weights(reference.w_, feature_names)
    ])
    report["feature_names"] = feature_names
    report["interpretation_note"] = "Weights, fold stability, convergence, and examples describe the original full-training reference perceptron. The log-scaled calibrated perceptron is a separate fit. Correlated coefficients are conditional descriptions, not causal effects."
    report["interpretability_examples"] = [
        interpret.explain_headline(extractor, scaler, reference.w_, reference.b_, feature_names, text)
        for text in CASE_STUDY
    ]
    # Remove only obsolete figures produced by the previous model comparisons.
    for filename in ("confusion_baseline.png", "confusion_engineered_logreg.png"):
        (figs / filename).unlink(missing_ok=True)
    (results / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Reports, fitted perceptron, and eight figures written to {results}")


def write_csv(path, rows):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def provenance():
    source = hashlib.sha256()
    for path in [ROOT / "main.py", *sorted((ROOT / "src").glob("*.py"))]:
        source.update(path.relative_to(ROOT).as_posix().encode())
        source.update(b"\0")
        source.update(path.read_bytes())
    return {
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scikit-learn", "matplotlib")},
        "dataset_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                           for path in (DEFAULT_PATH, TEST_PATH)},
        "source_sha256": source.hexdigest(),
    }


if __name__ == "__main__":
    main()
