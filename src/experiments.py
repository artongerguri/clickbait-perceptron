"""Training-only paired validation and frozen-model casing checks."""

from numbers import Integral
import re

import numpy as np
from sklearn.model_selection import StratifiedKFold

from . import plotting_style as ps
from .evaluate import compute_metrics
from .models import LABELS, make_models


METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "precision", "recall",
           "f1", "roc_auc", "average_precision")


def _checked_corpus(headlines, labels):
    texts, y = np.asarray(list(headlines), dtype=object), np.asarray(labels)
    if y.ndim != 1 or len(texts) != len(y) or not len(texts):
        raise ValueError("Experiments require nonempty texts and matching 1D labels.")
    if set(np.unique(y)) != {0, 1}:
        raise ValueError("Experiments require both binary labels 0 and 1.")
    return texts, y


def evaluate_model(model, texts, labels):
    predictions, scores = predict_scores(model, texts)
    return compute_metrics(labels, predictions, scores)


def predict_scores(model, texts):
    """Transform text once, then reuse its features for labels and scores."""
    features = model[:-1].transform(texts)
    classifier = model["classifier"]
    return classifier.predict(features), classifier.decision_function(features)


def compare_cross_validation(headlines, labels, *, epochs=30, folds=5, seed=42):
    """Refit complete pipelines within each fold, including inner calibration."""
    texts, y = _checked_corpus(headlines, labels)
    if isinstance(folds, bool) or not isinstance(folds, Integral) or folds < 2:
        raise ValueError("folds must be an integer of at least 2.")
    if min(np.bincount(y.astype(int))) < folds:
        raise ValueError("Each class must contain at least folds samples.")
    scores = {name: [] for name in LABELS}
    weights, threshold_folds = [], []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    # Use the same validation posts for every model in a fold.
    for train, valid in splitter.split(texts, y):
        models = make_models(epochs, seed)
        for name, model in models.items():
            model.fit(texts[train], y[train])
            scores[name].append(evaluate_model(model, texts[valid], y[valid]))
        weights.append(models["averaged_perceptron"]["classifier"].w_.tolist())
        tuned = models["tuned_perceptron"]
        classifier = tuned["classifier"]
        raw = classifier.raw_decision_function(tuned["features"].transform(texts[valid]))
        threshold_folds.append({
            "selection": classifier.selection_,
            "zero_cutoff_validation": compute_metrics(y[valid], raw >= 0, raw),
        })
    zero_f1 = [fold["zero_cutoff_validation"]["f1"] for fold in threshold_folds]
    return {
        "n_samples": len(texts), "n_folds": int(folds),
        "models": {name: {metric: {
            "mean": float(np.mean([row[metric] for row in rows])),
            "std": float(np.std([row[metric] for row in rows])),
            "fold_scores": [row[metric] for row in rows],
        } for metric in METRICS} for name, rows in scores.items()},
        "perceptron_fold_weights": weights,
        "threshold_validation": {
            "protocol": "Each outer training fold has its own inner 80/20 fitting/calibration split. Transformations, weights, and cutoff stay frozen before outer validation. Cutoffs are never transferred to refitted models.",
            "folds": threshold_folds,
            "zero_cutoff_f1": {"mean": float(np.mean(zero_f1)), "fold_scores": zero_f1},
        },
    }


def _capitalized_tokens(text):
    """Uppercase ASCII token initials while preserving punctuation and spacing."""
    return re.sub(
        r"[A-Za-z0-9]+(?:['\u2018\u2019\u201b\u02bc\-][A-Za-z0-9]+)*",
        lambda match: match.group(0)[:1].upper() + match.group(0)[1:], str(text),
    )


def run_capitalization_experiments(models, headlines, labels):
    """Evaluate already-fitted models; no fitting occurs under interventions."""
    texts, y = _checked_corpus(headlines, labels)
    conditions = {"original": texts, "sentence_case": [text.capitalize() for text in texts],
                  "capitalized_tokens": [_capitalized_tokens(text) for text in texts]}
    variants = {}
    for name, model in models.items():
        original = None
        metrics = {}
        for condition, inputs in conditions.items():
            predictions, scores = predict_scores(model, inputs)
            if original is None:
                original = predictions
            metrics[condition] = compute_metrics(y, predictions, scores)
            # Count individual label changes because opposite flips can cancel in the totals.
            metrics[condition]["prediction_changes_vs_original"] = int(np.count_nonzero(predictions != original))
        variants[name] = {"n_features": model["classifier"].n_features_in_, "conditions": metrics}
    return {"variants": variants,
            "protocol": "All fitted models, transformations, and cutoffs remain frozen. Labels are unchanged. Sentence case uses str.capitalize(); capitalized tokens change only ASCII token initials, preserving punctuation and spacing. This measures specified casing changes, not new publishers or current news."}


def plot_capitalization_robustness(experiments, path):
    import matplotlib.pyplot as plt

    ps.apply_style()
    variants = experiments["variants"]
    x, width = np.arange(len(variants)), 0.24
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for offset, (condition, label) in enumerate([
        ("original", "Original"), ("sentence_case", "Sentence case"),
        ("capitalized_tokens", "Capitalized tokens"),
    ]):
        values = [variant["conditions"][condition]["f1"] for variant in variants.values()]
        bars = ax.bar(x + (offset - 1) * width, values, width,
                      color=ps.CATEGORICAL[offset], label=label)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xticks(x, ["Reference perceptron", "Log-scaled perceptron", "Word + char LogReg"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Clickbait F1")
    ax.set_title("Capitalization sensitivity with frozen models")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=9)
    ps.save(fig, path)
