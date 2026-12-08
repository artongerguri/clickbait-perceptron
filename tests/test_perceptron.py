"""Tests for the from-scratch averaged Perceptron.

These cover the properties the grading rubric cares about for a hand-rolled
learner: it must *converge* on linearly separable data (the Perceptron
convergence theorem), expose a correct and self-consistent scikit-learn-style
API, be reproducible under a fixed seed, respect ``max_epochs`` on
non-separable data, and guard its binary-only contract.
"""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from src.perceptron import AveragedPerceptron


@pytest.fixture
def separable():
    """Two well-separated Gaussian blobs -> linearly separable."""
    rng = np.random.default_rng(0)
    x_pos = rng.normal(loc=3.0, scale=0.5, size=(60, 3))
    x_neg = rng.normal(loc=-3.0, scale=0.5, size=(60, 3))
    X = np.vstack([x_pos, x_neg])
    y = np.array([1] * 60 + [0] * 60)
    return X, y


@pytest.fixture
def noisy():
    """Random features with random labels -> not linearly separable."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(80, 4))
    y = rng.integers(0, 2, size=80)
    return X, y


# --------------------------------------------------------------------------- #
# API basics                                                                  #
# --------------------------------------------------------------------------- #
class TestApi:
    def test_fit_returns_self(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=10)
        assert model.fit(X, y) is model

    def test_predict_shape(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=10).fit(X, y)
        assert model.predict(X).shape == (X.shape[0],)

    def test_predictions_are_known_labels(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=10).fit(X, y)
        assert set(np.unique(model.predict(X))).issubset({0, 1})

    def test_score_in_unit_interval(self, noisy):
        X, y = noisy
        model = AveragedPerceptron(max_epochs=10).fit(X, y)
        s = model.score(X, y)
        assert isinstance(s, float)
        assert 0.0 <= s <= 1.0

    def test_learned_attributes_exist(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=5).fit(X, y)
        assert model.w_.shape == (X.shape[1],)
        assert isinstance(model.b_, float)
        assert hasattr(model, "w_last_") and hasattr(model, "b_last_")
        assert model.n_updates_ >= 0

    def test_decision_function_sign_matches_predict(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=10).fit(X, y)
        scores = model.decision_function(X)
        reconstructed = np.where(scores > 0.0, 1, 0)
        np.testing.assert_array_equal(reconstructed, model.predict(X))


# --------------------------------------------------------------------------- #
# Convergence / learning                                                      #
# --------------------------------------------------------------------------- #
class TestConvergence:
    def test_converges_on_separable_data(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=50, random_state=0).fit(X, y)
        # Convergence theorem: a full mistake-free pass must occur.
        assert 0 in model.history_["epoch_updates"]
        # And the averaged model separates the training data (near-)perfectly.
        assert model.score(X, y) >= 0.98

    def test_vanilla_separates_perfectly(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=50, averaged=False,
                                   random_state=0).fit(X, y)
        assert model.score(X, y) == 1.0

    def test_early_stop_shrinks_history(self, separable):
        X, y = separable
        model = AveragedPerceptron(max_epochs=100, random_state=0).fit(X, y)
        # It converges well before 100 epochs, so training stops early.
        assert len(model.history_["epoch_updates"]) < 100

    def test_learns_signal_better_than_chance(self):
        # A single informative dimension buried in noise.
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, size=400)
        signal = (y * 2 - 1) * 1.5 + rng.normal(scale=1.0, size=400)
        noise = rng.normal(size=(400, 3))
        X = np.column_stack([signal, noise])
        model = AveragedPerceptron(max_epochs=30, random_state=0).fit(X, y)
        assert model.score(X, y) > 0.8


# --------------------------------------------------------------------------- #
# max_epochs / history bookkeeping                                            #
# --------------------------------------------------------------------------- #
class TestEpochs:
    def test_max_epochs_respected_on_noisy_data(self, noisy):
        X, y = noisy
        model = AveragedPerceptron(max_epochs=5, random_state=0).fit(X, y)
        # Non-separable: never a 0-update epoch, so all epochs run.
        assert len(model.history_["epoch_updates"]) == 5

    def test_history_lists_aligned(self, noisy):
        X, y = noisy
        model = AveragedPerceptron(max_epochs=7, random_state=0).fit(X, y)
        h = model.history_
        assert len(h["epoch_updates"]) == len(h["epoch_train_accuracy"])


# --------------------------------------------------------------------------- #
# Reproducibility                                                             #
# --------------------------------------------------------------------------- #
class TestReproducibility:
    def test_same_seed_same_weights(self, separable):
        X, y = separable
        a = AveragedPerceptron(max_epochs=20, random_state=7).fit(X, y)
        b = AveragedPerceptron(max_epochs=20, random_state=7).fit(X, y)
        np.testing.assert_allclose(a.w_, b.w_)
        assert a.b_ == pytest.approx(b.b_)

    def test_shuffle_false_is_order_deterministic(self, separable):
        X, y = separable
        a = AveragedPerceptron(max_epochs=10, shuffle=False).fit(X, y)
        b = AveragedPerceptron(max_epochs=10, shuffle=False).fit(X, y)
        np.testing.assert_allclose(a.w_, b.w_)


# --------------------------------------------------------------------------- #
# Contract guards                                                             #
# --------------------------------------------------------------------------- #
class TestContract:
    def test_rejects_non_binary(self):
        X = np.random.default_rng(0).normal(size=(30, 2))
        y = np.array([0, 1, 2] * 10)
        with pytest.raises(ValueError):
            AveragedPerceptron().fit(X, y)

    def test_averaged_default_true(self):
        assert AveragedPerceptron().averaged is True

    def test_arbitrary_label_values_preserved(self, separable):
        X, y = separable
        y2 = np.where(y == 1, 5, -3)  # relabel classes to {-3, 5}
        model = AveragedPerceptron(max_epochs=20, random_state=0).fit(X, y2)
        assert set(np.unique(model.classes_)) == {-3, 5}
        assert set(np.unique(model.predict(X))).issubset({-3, 5})

    @pytest.mark.parametrize("max_epochs", [0, -1, 1.5, True, "3", np.nan, np.inf])
    def test_rejects_invalid_epoch_count(self, max_epochs):
        with pytest.raises(ValueError, match="max_epochs"):
            AveragedPerceptron(max_epochs=max_epochs).fit([[-1.0], [1.0]], [0, 1])

    @pytest.mark.parametrize("rate", [0, -1, np.nan, np.inf, -np.inf, True, "1"])
    def test_rejects_invalid_learning_rate(self, rate):
        with pytest.raises(ValueError, match="learning_rate"):
            AveragedPerceptron(learning_rate=rate).fit([[-1.0], [1.0]], [0, 1])

    @pytest.mark.parametrize("X", [1.0, [-1.0, 1.0], [[[-1.0]], [[1.0]]]])
    def test_rejects_non_matrix_features(self, X):
        with pytest.raises(ValueError, match="2D"):
            AveragedPerceptron().fit(X, [0, 1])

    @pytest.mark.parametrize("X", [np.empty((0, 1)), np.empty((2, 0))])
    def test_rejects_empty_training_matrix(self, X):
        with pytest.raises(ValueError, match="at least one"):
            AveragedPerceptron().fit(X, [0, 1])

    @pytest.mark.parametrize("y", [[0], [0, 1, 0]])
    def test_rejects_mismatched_training_samples(self, y):
        with pytest.raises(ValueError, match="same number of samples"):
            AveragedPerceptron().fit([[-1.0], [1.0]], y)

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_training_features(self, bad_value):
        with pytest.raises(ValueError, match="finite"):
            AveragedPerceptron().fit([[bad_value], [1.0]], [0, 1])

    @pytest.mark.parametrize("bad_label", [np.nan, np.inf, -np.inf, None])
    def test_rejects_missing_or_nonfinite_labels(self, bad_label):
        with pytest.raises(ValueError, match="labels"):
            AveragedPerceptron().fit([[-1.0], [1.0]], [0, bad_label])

    @pytest.mark.parametrize("bad_label", [np.nan, np.inf, -np.inf])
    def test_rejects_nonfinite_labels_in_object_arrays(self, bad_label):
        y = np.array([0, bad_label], dtype=object)
        with pytest.raises(ValueError, match="finite labels"):
            AveragedPerceptron().fit([[-1.0], [1.0]], y)

    @pytest.mark.parametrize("labels", [
        [2 ** 100, 2 ** 100 + 1],
        [Decimal("0"), Decimal("1")],
        [Fraction(0), Fraction(1)],
    ])
    def test_preserves_finite_object_numeric_labels(self, labels):
        X = [[-1.0], [1.0]]
        y = np.array(labels, dtype=object)
        model = AveragedPerceptron().fit(X, y)
        np.testing.assert_array_equal(model.predict(X), y)

    def test_rejects_multioutput_labels(self):
        with pytest.raises(ValueError, match="1D label array"):
            AveragedPerceptron().fit([[-1.0], [1.0]], [[0, 1], [1, 0]])

    def test_accepts_string_labels_and_single_column_targets(self):
        X = [[-1.0], [1.0]]
        model = AveragedPerceptron(max_epochs=np.int64(5)).fit(
            X, [["news"], ["clickbait"]]
        )
        np.testing.assert_array_equal(model.predict(X), ["news", "clickbait"])
        assert model.score(X, [["news"], ["clickbait"]]) == 1.0


class TestPredictionValidation:
    def test_rejects_prediction_before_fit(self):
        with pytest.raises(ValueError, match="not fitted"):
            AveragedPerceptron().predict([[1.0]])

    @pytest.mark.parametrize("X", [[-1.0], [[-1.0, 1.0]], [[np.nan]], [[np.inf]]])
    def test_rejects_invalid_prediction_features(self, X):
        model = AveragedPerceptron().fit([[-1.0], [1.0]], [0, 1])
        with pytest.raises(ValueError):
            model.predict(X)

    def test_empty_prediction_batch_preserves_shape(self):
        model = AveragedPerceptron().fit([[-1.0], [1.0]], [0, 1])
        X_empty = np.empty((0, 1))
        assert model.predict(X_empty).shape == (0,)
        assert model.decision_function(X_empty).shape == (0,)

    def test_rejects_mismatched_scoring_labels(self):
        model = AveragedPerceptron().fit([[-1.0], [1.0]], [0, 1])
        with pytest.raises(ValueError, match="same number of samples"):
            model.score([[-1.0], [1.0]], [0])

    def test_rejects_empty_scoring_batch(self):
        model = AveragedPerceptron().fit([[-1.0], [1.0]], [0, 1])
        with pytest.raises(ValueError, match="at least one sample"):
            model.score(np.empty((0, 1)), [])


def _explicit_state_average(X, y, epochs, rate=1.0, sample_weight=None):
    """Independent oracle: store states instead of using weighted caches."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    signed = np.where(y == np.unique(y)[1], 1.0, -1.0)
    weights = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight)
    w, b = np.zeros(X.shape[1]), 0.0
    states, biases, counts = [w.copy()], [b], []
    for _ in range(epochs):
        updates = 0
        for i in range(len(y)):
            if signed[i] * (w @ X[i] + b) <= 0:
                delta = rate * signed[i] * weights[i]
                w = w + delta * X[i]
                b = b + delta
                updates += 1
            states.append(w.copy())
            biases.append(b)
        counts.append(updates)
        if not updates:
            break
    return np.mean(states, axis=0), np.mean(biases), w, b, counts


class TestAveragingArithmetic:
    @pytest.mark.parametrize("epochs,expected_w,expected_b,updates", [
        (1, 1.0, -1 / 3, [2]), (2, 1.4, -0.2, [2, 0]),
    ])
    def test_hand_calculated_states_include_initial_and_non_updates(
            self, epochs, expected_w, expected_b, updates):
        model = AveragedPerceptron(max_epochs=epochs, shuffle=False).fit([[-1.], [1.]], [0, 1])
        # First pass: (0,0), (1,-1), (2,0). Second pass adds (2,0) twice.
        np.testing.assert_allclose(model.w_, [expected_w], rtol=0, atol=1e-12)
        assert model.b_ == pytest.approx(expected_b)
        np.testing.assert_array_equal(model.w_last_, [2.])
        assert model.b_last_ == 0
        assert model.history_["epoch_updates"] == updates

    @pytest.mark.parametrize("seed", range(5))
    @pytest.mark.parametrize("rate", [0.25, 1.0])
    def test_matches_explicit_snapshot_oracle(self, seed, rate):
        X = np.random.default_rng(seed).normal(size=(12, 3)) + [0.7, -0.2, 0.4]
        y = np.array(["first", "second"] * 6)
        expected_w, expected_b, raw_w, raw_b, counts = _explicit_state_average(X, y, 5, rate)
        model = AveragedPerceptron(max_epochs=5, learning_rate=rate, shuffle=False).fit(X, y)
        np.testing.assert_allclose(model.w_, expected_w, rtol=0, atol=1e-12)
        assert model.b_ == pytest.approx(expected_b, abs=1e-12)
        np.testing.assert_allclose(model.w_last_, raw_w, rtol=0, atol=1e-12)
        assert model.b_last_ == pytest.approx(raw_b)
        assert model.history_["epoch_updates"] == counts

    def test_nonaveraged_returns_last_iterate(self):
        model = AveragedPerceptron(max_epochs=1, shuffle=False, averaged=False).fit([[-1.], [1.]], [0, 1])
        np.testing.assert_array_equal(model.w_, [2.])
        assert model.b_ == 0


class TestSparseAndWeightedAveraging:
    @pytest.mark.parametrize("representation", ["dense", "csr", "duplicate_csr"])
    @pytest.mark.parametrize("weighted", [False, True])
    def test_matches_independent_oracle(self, representation, weighted):
        from scipy.sparse import csr_matrix
        X = np.array([[2., -1., 0.], [0., 3., 1.], [-2., 0., 1.],
                      [1., 1., -1.], [0., -1., 2.], [-1., 2., 0.]])
        y = np.array([0, 1] * 3)
        weights = np.array([0.5, 0.25, 2., 1.75, 0.5, 1.25]) if weighted else None
        if representation == "csr":
            inputs = csr_matrix(X)
        elif representation == "duplicate_csr":
            data, columns, pointers = [], [], [0]
            for row in X:
                for column in np.flatnonzero(row)[::-1]:
                    data.extend([row[column] / 4, 3 * row[column] / 4])
                    columns.extend([column, column])
                pointers.append(len(data))
            inputs = csr_matrix((data, columns, pointers), shape=X.shape)
            assert not inputs.has_canonical_format
        else:
            inputs = X
        expected_w, expected_b, raw_w, raw_b, counts = _explicit_state_average(X, y, 7, 0.25, weights)
        model = AveragedPerceptron(max_epochs=7, learning_rate=0.25, shuffle=False).fit(
            inputs, y, sample_weight=weights)
        np.testing.assert_allclose(model.w_, expected_w, rtol=0, atol=1e-12)
        assert model.b_ == pytest.approx(expected_b, abs=1e-12)
        np.testing.assert_allclose(model.w_last_, raw_w, rtol=0, atol=1e-12)
        assert model.b_last_ == pytest.approx(raw_b)
        assert model.history_["epoch_updates"] == counts
        np.testing.assert_allclose(model.decision_function(inputs), X @ expected_w + expected_b, atol=1e-12)

    @pytest.mark.parametrize("weights", [[0, 1], [-1, 1], [np.nan, 1], [np.inf, 1], [1], [[1], [1]]])
    def test_invalid_weights(self, weights):
        with pytest.raises(ValueError, match="sample_weight"):
            AveragedPerceptron().fit([[-1.], [1.]], [0, 1], sample_weight=weights)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
