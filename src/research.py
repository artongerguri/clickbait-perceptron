"""Executable training-only search, matched representation study and nested CV.

This replaces the historical, non-executable prototype record. It specifies a
new experiment rather than claiming to reconstruct undocumented prototypes.
"""

import hashlib
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, PolynomialFeatures, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from .evaluate import compute_metrics
from .features import FeatureExtractor
from .models import make_tfidf_features
from .perceptron import AveragedPerceptron
from .threshold import select_f1_threshold

REPRESENTATIONS = ("engineered", "log_engineered", "word", "word_char", "interactions")
MATCHED_REPRESENTATIONS = ("engineered", "log_engineered", "log_without_phrases",
                           "word_char", "hybrid")
SELECTION_RULE = ("Maximum development clickbait F1; ties within 1e-12 prefer ordinary "
                  "updates, fewer features, fewer epochs, then representation name. "
                  "Fixed in this executable revision before its fresh run; not a historical preregistration.")


def _without_phrases(texts):
    extractor = FeatureExtractor()
    keep = [i for i, name in enumerate(extractor.feature_names)
            if name not in {"clickbait_phrase_count", "has_clickbait_phrase"}]
    return extractor.transform(texts)[:, keep]


def make_representation(name):
    if name in {"word", "word_char"}:
        return make_tfidf_features(word_only=name == "word")
    if name == "hybrid":
        return FeatureUnion([("tfidf", make_tfidf_features()),
                             ("custom", make_representation("log_engineered"))])
    if name not in {"engineered", "log_engineered", "log_without_phrases", "interactions"}:
        raise ValueError(f"Unknown representation: {name}")
    extract = _without_phrases if name == "log_without_phrases" else FeatureExtractor().transform
    steps = [("extract", FunctionTransformer(extract))]
    if name.startswith("log_"):
        steps.append(("log", FunctionTransformer(np.log1p)))
    if name == "interactions":
        steps.append(("products", PolynomialFeatures(degree=2, interaction_only=True,
                                                     include_bias=False)))
    return Pipeline([*steps, ("scale", StandardScaler())])


def split_three(labels, seed=42):
    """One stratified 60/20/20 split; indices are relative to supplied training data."""
    indices = np.arange(len(labels))
    remaining, development = train_test_split(indices, test_size=0.2,
                                               stratify=labels, random_state=seed)
    # A quarter of the remaining 80% reserves 20% of all posts for calibration.
    fitting, calibration = train_test_split(remaining, test_size=0.25,
                                            stratify=np.asarray(labels)[remaining], random_state=seed)
    return fitting, calibration, development


def _index_record(indices, labels):
    return {"samples": len(indices), "clickbait": int(np.asarray(labels)[indices].sum()),
            "indices_sha256": hashlib.sha256(np.asarray(indices, dtype="<i8").tobytes()).hexdigest()}


def _fit_learner(X, labels, *, epochs, balanced, seed):
    weights = compute_sample_weight("balanced", labels) if balanced else None
    return AveragedPerceptron(max_epochs=epochs, random_state=seed).fit(
        X, labels, sample_weight=weights)


def _score_candidate(features, labels, indices, *, name, epochs, balanced, seed):
    fitting, calibration, development = indices
    X_fit, X_calibration, X_development = features
    started = time.perf_counter()
    learner = _fit_learner(X_fit, labels[fitting], epochs=epochs, balanced=balanced, seed=seed)
    calibration_scores = learner.decision_function(X_calibration)
    cutoff = select_f1_threshold(labels[calibration], calibration_scores)
    scores = learner.decision_function(X_development)
    return {"representation": name, "balanced": balanced, "epochs": epochs,
            "n_features": X_fit.shape[1], "threshold": cutoff,
            "development": compute_metrics(labels[development], scores >= cutoff, scores),
            "zero_cutoff_development": compute_metrics(labels[development], scores >= 0, scores),
            "fit_and_calibrate_seconds": round(time.perf_counter() - started, 4)}


def choose_candidate(candidates):
    best = max(c["development"]["f1"] for c in candidates)
    tied = [c for c in candidates if abs(c["development"]["f1"] - best) <= 1e-12]
    return min(tied, key=lambda c: (c["balanced"], c["n_features"], c["epochs"], c["representation"]))


def run_search(texts, labels, *, seed=42, epoch_budgets=(10, 30), progress=None):
    texts, labels = np.asarray(texts), np.asarray(labels)
    indices = split_three(labels, seed)
    fitting, calibration, development = indices
    candidates = []
    for name in REPRESENTATIONS:
        transform = make_representation(name)
        features = (transform.fit_transform(texts[fitting], labels[fitting]),
                    transform.transform(texts[calibration]), transform.transform(texts[development]))
        # Reuse the fitted representation across update rules and epoch counts.
        for balanced in (False, True):
            for epochs in epoch_budgets:
                candidates.append(_score_candidate(features, labels, indices, name=name,
                    epochs=epochs, balanced=balanced, seed=seed))
        if progress:
            progress(f"Search {name}: best development F1 "
                     f"{max(c['development']['f1'] for c in candidates if c['representation'] == name):.4f}")
    return {"experiment": "Fresh executable search; historical prototype scores superseded",
            "seed": seed, "epoch_budgets": list(epoch_budgets),
            "protocol": "Stratified 60/20/20 fitting/calibration/development; all learned transforms and sample weights use fitting data only.",
            "balanced_update": "n_fit / (2 * fitting_class_count) multiplies that example's perceptron update; averaging counter still advances once per example.",
            "split": {name: _index_record(idx, labels) for name, idx in
                      zip(("fitting", "calibration", "development"), indices)},
            "selection_rule": SELECTION_RULE,
            "candidates": candidates, "selected": choose_candidate(candidates)}


def run_representation_study(texts, labels, *, seed=42, epochs=30, progress=None):
    texts, labels = np.asarray(texts), np.asarray(labels)
    indices = split_three(labels, seed)
    fitting, calibration, development = indices
    rows = []
    for name in MATCHED_REPRESENTATIONS:
        transform = make_representation(name)
        features = (transform.fit_transform(texts[fitting], labels[fitting]),
                    transform.transform(texts[calibration]), transform.transform(texts[development]))
        rows.append(_score_candidate(features, labels, indices, name=name, epochs=epochs,
                                     balanced=False, seed=seed))
        if progress:
            progress(f"Matched {name}: development F1 {rows[-1]['development']['f1']:.4f}")
    return {"protocol": "Identical 60/20/20 split, ordinary averaged perceptron, 30 epochs by default, separate F1 cutoff for each fitted representation; development data only.",
            "seed": seed, "epochs": epochs,
            "phrase_ablation": "Remove both clickbait_phrase_count and has_clickbait_phrase before log1p and training-fitted scaling; all remaining values unchanged.",
            "hybrid": "Concatenate the two independently L2-normalized TF-IDF branches and the 32 log1p/standardized custom features; no extra branch-weight tuning.",
            "interpretation": "Descriptive sensitivity study, not included in the 20-candidate selection procedure and not evidence of independent feature provenance.",
            "split": {name: _index_record(idx, labels) for name, idx in
                      zip(("fitting", "calibration", "development"), indices)}, "candidates": rows}


def fit_selected_and_evaluate(texts, labels, evaluation_texts, evaluation_labels, candidate, *, seed=42):
    texts, labels = np.asarray(texts), np.asarray(labels)
    fitting, calibration = train_test_split(np.arange(len(labels)), test_size=0.2,
                                             stratify=labels, random_state=seed)
    transform = make_representation(candidate["representation"])
    X_fit = transform.fit_transform(texts[fitting], labels[fitting])
    learner = _fit_learner(X_fit, labels[fitting], epochs=candidate["epochs"],
                           balanced=candidate["balanced"], seed=seed)
    cutoff = select_f1_threshold(labels[calibration],
        learner.decision_function(transform.transform(texts[calibration])))
    scores = learner.decision_function(transform.transform(evaluation_texts))
    return {"configuration": {key: candidate[key] for key in ("representation", "balanced", "epochs")},
            "fit_samples": len(fitting), "calibration_samples": len(calibration),
            "threshold": cutoff,
            "metrics": compute_metrics(evaluation_labels, scores >= cutoff, scores)}


def run_nested_validation(texts, labels, *, seed=42, folds=5, epoch_budgets=(10, 30), progress=None):
    texts, labels = np.asarray(texts), np.asarray(labels)
    records = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for number, (train, valid) in enumerate(splitter.split(texts, labels), 1):
        if progress:
            progress(f"Nested fold {number}/{folds}: repeating the complete configuration search")
        # Keep the outer validation posts out of both model selection and calibration.
        search = run_search(texts[train], labels[train], seed=seed,
                            epoch_budgets=epoch_budgets, progress=progress)
        evaluated = fit_selected_and_evaluate(texts[train], labels[train], texts[valid],
                                              labels[valid], search["selected"], seed=seed)
        records.append({"outer_training": _index_record(train, labels),
                        "outer_validation": _index_record(valid, labels),
                        "search": search, **evaluated})
        if progress:
            progress(f"Nested fold {number}: outer F1 {evaluated['metrics']['f1']:.4f}")
    metrics = {key: {"mean": float(np.mean([r["metrics"][key] for r in records])),
                     "std": float(np.std([r["metrics"][key] for r in records])),
                     "fold_scores": [r["metrics"][key] for r in records]}
               for key in records[0]["metrics"] if key != "confusion_matrix"}
    return {"protocol": "Full 20-candidate search confined to each outer training fold, followed by a fresh inner 80/20 fit/calibration split and one outer evaluation.",
            "limitation": "Earlier human inspection of this corpus remains; nesting the automatic procedure does not create an untouched evaluation.",
            "seed": seed, "n_folds": folds, "metrics": metrics, "folds": records}
