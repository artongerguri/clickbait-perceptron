"""NumPy binary perceptron with cached parameter averaging.

Update on non-positive signed margins; predict positive for scores strictly > 0.
The averaging counter advances on every example, including non-updates, and
includes the initial zero state (Hal Daumé III's cache convention).
"""

from __future__ import annotations

from numbers import Integral, Number, Real

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin


class AveragedPerceptron(ClassifierMixin, BaseEstimator):
    """Binary dense/CSR perceptron with optional averaging and shuffling.

    ``max_epochs`` caps passes; ``random_state`` seeds their order. A constant
    positive ``learning_rate`` rescales the zero-initialized trajectory, apart
    from numerical effects. ``verbose`` prints epoch diagnostics.

    ``w_``/``b_`` hold prediction parameters; ``w_last_``/``b_last_`` retain the
    final running parameters. ``history_`` records update counts and prediction
    accuracy per epoch. ``n_updates_`` includes zero-margin update events.
    """

    def __init__(
        self,
        max_epochs: int = 30,
        learning_rate: float = 1.0,
        shuffle: bool = True,
        averaged: bool = True,
        random_state: int | None = 42,
        verbose: bool = False,
    ) -> None:
        self.max_epochs = max_epochs
        self.learning_rate = learning_rate
        self.shuffle = shuffle
        self.averaged = averaged
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight=None) -> "AveragedPerceptron":
        """Fit two classes; positive sample weights optionally scale updates.

        Class-balanced weights are used only by explicit research candidates.
        Ordinary final pipelines use unit weights. CSR rows are canonicalized
        so duplicate column indices contribute exactly once after summation.
        """
        if (
            isinstance(self.max_epochs, bool)
            or not isinstance(self.max_epochs, Integral)
            or self.max_epochs <= 0
        ):
            raise ValueError("max_epochs must be a positive integer.")
        if (
            isinstance(self.learning_rate, bool)
            or not isinstance(self.learning_rate, Real)
            or not np.isfinite(self.learning_rate)
            or self.learning_rate <= 0
        ):
            raise ValueError("learning_rate must be a finite positive number.")

        X = self._validate_X(X)
        y = self._validate_y(y, X.shape[0])
        classes = np.unique(y)
        if classes.size != 2:
            raise ValueError("AveragedPerceptron supports binary classification only.")

        # Map the two class labels to {-1, +1} for the margin formulation.
        self.classes_ = classes
        positive = y == classes[1]
        y_pm = np.where(positive, 1.0, -1.0)

        n_samples, n_features = X.shape
        if sample_weight is None:
            weights = np.ones(n_samples)
        else:
            weights = np.asarray(sample_weight, dtype=float)
            if (weights.shape != (n_samples,) or not np.isfinite(weights).all()
                    or (weights <= 0).any()):
                raise ValueError("sample_weight must contain one finite positive value per sample.")
        self.n_features_in_ = n_features
        rng = np.random.default_rng(self.random_state)
        sparse_input = sparse.issparse(X)

        # Current and cached (for averaging) parameters.
        w = np.zeros(n_features, dtype=np.float64)
        b = 0.0
        u = np.zeros(n_features, dtype=np.float64)  # cached weighted sum
        beta = 0.0
        counter = 1.0
        lr = self.learning_rate

        self.history_ = {"epoch_updates": [], "epoch_train_accuracy": []}
        self.n_updates_ = 0

        for epoch in range(self.max_epochs):
            order = rng.permutation(n_samples) if self.shuffle else np.arange(n_samples)
            updates = 0

            for i in order:
                yi = y_pm[i]
                if sparse_input:
                    # Only the stored columns of a sparse row can affect its score or update.
                    start, stop = X.indptr[i:i + 2]
                    columns, xi = X.indices[start:stop], X.data[start:stop]
                    score = w[columns] @ xi + b
                else:
                    xi = X[i]
                    score = w @ xi + b
                # Update at a non-positive margin, including prediction ties.
                if yi * score <= 0.0:
                    delta = lr * yi * weights[i]
                    if sparse_input:
                        w[columns] += delta * xi
                        u[columns] += delta * counter * xi
                    else:
                        w += delta * xi
                        u += delta * counter * xi
                    b += delta
                    beta += delta * counter
                    updates += 1
                counter += 1.0

            self.n_updates_ += updates

            # Weights currently in effect for this epoch's bookkeeping.
            if self.averaged:
                # The cache gives the average without storing a weight vector at every step.
                w_eff = w - u / counter
                b_eff = b - beta / counter
            else:
                w_eff, b_eff = w, b

            train_acc = np.mean((X @ w_eff + b_eff > 0.0) == positive)
            self.history_["epoch_updates"].append(int(updates))
            self.history_["epoch_train_accuracy"].append(float(train_acc))

            if self.verbose:
                print(
                    f"  epoch {epoch + 1:>3}/{self.max_epochs}: "
                    f"updates={updates:>6d}  train_acc={train_acc:.4f}"
                )

            # A zero-update epoch separates training data with the running weights.
            if updates == 0:
                if self.verbose:
                    print(f"  converged after {epoch + 1} epochs (0 updates).")
                break

        # Reuse the final epoch's parameters, keeping independent stored arrays.
        self.w_, self.b_ = w_eff.copy(), b_eff
        self.w_last_, self.b_last_ = w.copy(), b
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Unbounded decision score; ``> 0`` means the positive class."""
        if not hasattr(self, "w_"):
            raise ValueError("The model is not fitted. Call fit before prediction.")
        X = self._validate_X(X, allow_empty=True)
        if X.shape[1] != self.w_.size:
            raise ValueError(f"X must have {self.w_.size} features; got {X.shape[1]}.")
        return X @ self.w_ + self.b_

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict the original class labels."""
        scores = self.decision_function(X)
        return self.classes_[(scores > 0.0).astype(np.intp)]

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Mean accuracy on ``(X, y)``."""
        predictions = self.predict(X)
        if predictions.size == 0:
            raise ValueError("Scoring requires at least one sample.")
        labels = self._validate_y(y, predictions.size)
        return float(np.mean(predictions == labels))

    @staticmethod
    def _validate_X(X: np.ndarray, *, allow_empty: bool = False) -> np.ndarray:
        if sparse.issparse(X):
            X = sparse.csr_matrix(X, dtype=np.float64, copy=True)
            X.sum_duplicates()
            X.sort_indices()
            finite = np.isfinite(X.data).all()
        else:
            X = np.asarray(X, dtype=np.float64)
            finite = np.isfinite(X).all()
        if X.ndim != 2:
            raise ValueError("X must be a 2D feature matrix.")
        if X.shape[1] == 0:
            raise ValueError("X must contain at least one feature.")
        if not allow_empty and X.shape[0] == 0:
            raise ValueError("X must contain at least one sample.")
        if not finite:
            raise ValueError("X must contain only finite values.")
        return X

    @staticmethod
    def _validate_y(y: np.ndarray, n_samples: int) -> np.ndarray:
        y = np.asarray(y)
        if y.ndim == 2 and y.shape[1] == 1:
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError("y must be a 1D label array or a single column.")
        if y.size != n_samples:
            raise ValueError("X and y must contain the same number of samples.")
        if any(label is None for label in y):
            raise ValueError("y must not contain missing labels.")
        if np.issubdtype(y.dtype, np.number) and not np.isfinite(y).all():
            raise ValueError("y must contain only finite labels.")
        if y.dtype == object and any(
            isinstance(label, Number) and (label != label or abs(label) == np.inf)
            for label in y
        ):
            raise ValueError("y must contain only finite labels.")
        return y
