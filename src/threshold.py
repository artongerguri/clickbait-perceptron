"""Select a perceptron decision threshold on separate training-only data.

The scaler and weights stay frozen after threshold selection. Refitting the
perceptron would change its margin scale and invalidate the selected threshold.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score, precision_recall_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .evaluate import compute_metrics
from .perceptron import AveragedPerceptron


def select_f1_threshold(labels, scores) -> float:
    """Maximize binary F1 for score >= threshold, treating tied scores together.

    Explicitly consider zero. F1 ties prefer the
    cutoff closest to zero, then the larger cutoff. No model is fitted here.
    """
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if (labels.ndim != 1 or scores.ndim != 1 or labels.size != scores.size
            or set(np.unique(labels)) != {0, 1} or not np.isfinite(scores).all()):
        raise ValueError("Threshold selection requires both binary classes and matching finite scores.")
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    # The last point on the precision-recall curve has no matching threshold.
    total = precision[:-1] + recall[:-1]
    values = np.divide(2 * precision[:-1] * recall[:-1], total,
                       out=np.zeros_like(total), where=total > 0)
    candidates = np.append(thresholds, 0.0)
    values = np.append(values, f1_score(labels, scores >= 0))
    best = np.flatnonzero(np.isclose(values, values.max(), rtol=0, atol=1e-12))
    index = min(best, key=lambda i: (abs(candidates[i]), -candidates[i]))
    return float(candidates[index])


class F1TunedPerceptron(ClassifierMixin, BaseEstimator):
    """Fit on 80% and choose an F1 cutoff on the remaining 20% of supplied data.

    Input contains nonnegative engineered features. Apply log1p before scaling.
    Outer validation/test data must never be passed to fit. Decision scores are
    centered at the chosen cutoff.
    """

    def __init__(self, max_epochs=30, calibration_size=0.2, random_state=42):
        self.max_epochs = max_epochs
        self.calibration_size = calibration_size
        self.random_state = random_state

    def fit(self, X, y):
        X = AveragedPerceptron._validate_X(X)
        self.n_features_in_ = X.shape[1]
        X = self._transform(X)
        y = np.asarray(y)
        if y.ndim != 1 or y.size != len(X) or set(np.unique(y)) != {0, 1}:
            raise ValueError("Tuned perceptron requires matching binary labels 0/1.")
        if not 0 < self.calibration_size < 1:
            raise ValueError("calibration_size must be between zero and one.")
        n_calibration = max(2, int(np.ceil(len(y) * self.calibration_size)))
        if np.bincount(y.astype(int)).min() < 2 or n_calibration > len(y) - 2:
            raise ValueError("Separate fitting and calibration require at least two examples of each class.")
        self.fit_indices_, self.calibration_indices_ = train_test_split(
            np.arange(len(y)), test_size=n_calibration,
            stratify=y, random_state=self.random_state,
        )
        self.scaler_ = StandardScaler()
        # Estimate means and scales only from the posts used to learn the weights.
        X_fit = self.scaler_.fit_transform(X[self.fit_indices_])
        self.model_ = AveragedPerceptron(
            max_epochs=self.max_epochs, random_state=self.random_state,
        ).fit(X_fit, y[self.fit_indices_])
        scores = self.model_.decision_function(self.scaler_.transform(X[self.calibration_indices_]))
        calibration_y = y[self.calibration_indices_]
        self.threshold_ = select_f1_threshold(calibration_y, scores)
        self.selection_ = {
            "objective": "clickbait F1",
            "feature_transform": "log1p then StandardScaler",
            "fit_samples": len(self.fit_indices_),
            "calibration_samples": len(self.calibration_indices_),
            "threshold": self.threshold_,
            "prediction_rule": "raw_score >= threshold",
            "zero_cutoff": compute_metrics(calibration_y, scores >= 0, scores),
            "selected_cutoff": compute_metrics(calibration_y, scores >= self.threshold_, scores),
            "protocol": "Stratified fit/calibration split of supplied training data only. Scaler and weights fit only on fitting subset and remain frozen after selecting the cutoff.",
        }
        self.classes_ = np.array([0, 1])
        return self

    def raw_decision_function(self, X):
        if not hasattr(self, "model_"):
            raise ValueError("The model is not fitted. Call fit before prediction.")
        return self.model_.decision_function(self.scaler_.transform(self._transform(X)))

    @staticmethod
    def _transform(X):
        X = np.asarray(X, dtype=float)
        if not np.isfinite(X).all() or (X < 0).any():
            raise ValueError("Log-transformed features must be finite and nonnegative.")
        return np.log1p(X)

    def decision_function(self, X):
        return self.raw_decision_function(X) - self.threshold_

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)

    def score(self, X, y):
        predictions = self.predict(X)
        if predictions.size == 0:
            raise ValueError("Scoring requires at least one sample.")
        labels = AveragedPerceptron._validate_y(y, len(predictions))
        return float(np.mean(predictions == labels))
