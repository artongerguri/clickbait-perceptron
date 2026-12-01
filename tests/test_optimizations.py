"""Verify calibration isolation, tied scores, and the learned text baseline."""

import numpy as np
import pytest

from src import experiments, threshold
from src.models import make_models


@pytest.mark.parametrize("labels,scores,expected", [
    ([0, 1, 1], [-2, -1, -1], -1),
    ([0, 1, 1], [-1, -1, -1], -1),
    ([0, 1], [-2, 1], 0),
])
def test_f1_threshold_treats_ties_together_and_prefers_zero(labels, scores, expected):
    assert threshold.select_f1_threshold(labels, scores) == expected


@pytest.mark.parametrize("labels,scores", [
    ([0, 1], [np.inf, 0]), ([0, 1], [np.nan, 0]),
    ([1, 1], [0, 1]), ([0, 1], [0]),
])
def test_threshold_rejects_invalid_selection_data(labels, scores):
    with pytest.raises(ValueError):
        threshold.select_f1_threshold(labels, scores)


def test_calibration_does_not_fit_the_scaler_or_change_model_weights(monkeypatch):
    snapshots = []
    original = threshold.AveragedPerceptron

    class ObservedPerceptron(original):
        def fit(self, X, y):
            super().fit(X, y)
            snapshots.append((self.w_.copy(), self.b_))
            return self

    monkeypatch.setattr(threshold, "AveragedPerceptron", ObservedPerceptron)
    X = np.column_stack([np.arange(40), np.arange(40) ** 2])
    y = np.array([0, 1] * 20)
    model = threshold.F1TunedPerceptron(max_epochs=3).fit(X, y)
    fit, calibration = model.fit_indices_, model.calibration_indices_
    assert not set(fit) & set(calibration)
    assert set(fit) | set(calibration) == set(range(40))
    np.testing.assert_allclose(model.scaler_.mean_, np.log1p(X[fit]).mean(axis=0))
    assert not np.allclose(model.scaler_.mean_, np.log1p(X).mean(axis=0))
    assert len(snapshots) == 1
    np.testing.assert_array_equal(model.model_.w_, snapshots[0][0])
    assert model.model_.b_ == snapshots[0][1]
    scores = model.raw_decision_function(X)
    np.testing.assert_array_equal(model.predict(X), scores >= model.threshold_)
    assert model.selection_["selected_cutoff"]["f1"] >= model.selection_["zero_cutoff"]["f1"]


def test_nested_threshold_selection_never_sees_outer_validation(monkeypatch):
    texts = [f"sample{i} a news post about the city" for i in range(20)]
    labels = np.array([0, 1] * 10)
    records = []

    class ObservedTuned(threshold.F1TunedPerceptron):
        def fit(self, X, y):
            super().fit(X, y)
            self.record = {"fit": set(X[self.fit_indices_, 0]),
                           "calibration": set(X[self.calibration_indices_, 0])}
            records.append(self.record)
            return self

        def predict(self, X):
            self.record["validation"] = set(X[:, 0])
            return super().predict(X)

    import src.models as models_module
    from sklearn.preprocessing import FunctionTransformer
    def identities(inputs):
        return np.array([int(text.split()[0][6:]) for text in inputs], dtype=float).reshape(-1, 1)
    original_models = models_module.make_models
    def observed_models(epochs, seed):
        models = original_models(epochs, seed)
        models["tuned_perceptron"].set_params(features=FunctionTransformer(identities),
            classifier=ObservedTuned(max_epochs=epochs, random_state=seed))
        return models
    monkeypatch.setattr(experiments, "make_models", observed_models)
    result = experiments.compare_cross_validation(texts, labels, epochs=2, folds=2)
    assert len(records) == 2
    for record in records:
        assert not record["fit"] & record["calibration"]
        assert not (record["fit"] | record["calibration"]) & record["validation"]
        assert record["fit"] | record["calibration"] | record["validation"] == set(range(20))
    assert len(result["threshold_validation"]["folds"]) == 2


def test_word_character_baseline_retains_emoji_and_freezes_both_vocabularies():
    texts = ["You will love this party \U0001f389", "Which trick works for you?",
             "Council adopts new budget", "Scientists publish a research report"]
    model = make_models()["word_char_logreg"].fit(texts, [1, 1, 0, 0])
    branches = dict(model["features"].transformer_list)
    assert any("\U0001f389" in term for term in branches["char"].vocabulary_)
    snapshots = {name: (dict(v.vocabulary_), v.idf_.copy()) for name, v in branches.items()}
    scores = model.decision_function(["YOU WILL LOVE THIS PARTY \U0001f389",
                                     "you will love this party \U0001f389"])
    assert scores[0] == pytest.approx(scores[1])
    model.predict(["zyxnovelword appears here"])
    casing_probe = ["  you  won’t believe café’s ＮＡＳＡ\tnews! \U0001f389"]
    np.testing.assert_allclose(
        model.decision_function(casing_probe),
        model.decision_function([experiments._capitalized_tokens(casing_probe[0])]),
    )
    for name, vectorizer in branches.items():
        assert vectorizer.vocabulary_ == snapshots[name][0]
        np.testing.assert_array_equal(vectorizer.idf_, snapshots[name][1])
    assert "zyxnovelword" not in branches["word"].vocabulary_
    assert model["classifier"].n_features_in_ == sum(len(v.vocabulary_) for v in branches.values())
    assert model["classifier"].class_weight == "balanced"


@pytest.mark.parametrize("values", [[[-1], [0], [1], [2]], [[0], [np.inf], [1], [2]]])
def test_log_transform_rejects_negative_or_nonfinite_features(values):
    with pytest.raises(ValueError):
        threshold.F1TunedPerceptron().fit(values, [0, 1, 0, 1])
