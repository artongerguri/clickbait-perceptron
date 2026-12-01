"""Check paired folds, learned-transform isolation, and casing-only changes."""

import json

import numpy as np
import pytest

from src import experiments
from src.features import FeatureExtractor
from src.models import make_models


@pytest.fixture
def corpus():
    texts = [f"sample{i} " + ("You won't believe these amazing tricks!" if i % 2
                              else "Council adopts a new budget after debate") for i in range(12)]
    return texts, np.array([0, 1] * 6)


def test_cross_validation_keeps_every_learned_transform_inside_training(monkeypatch, corpus):
    texts, labels = corpus
    records = []
    def observed_models(epochs, seed):
        models = make_models(epochs, seed)
        for name, model in models.items():
            original_fit = model.fit
            def fit(inputs, y, model=model, name=name, original_fit=original_fit):
                original_fit(inputs, y)
                records.append((name, model, list(inputs), np.array(y)))
                return model
            model.fit = fit
        return models
    monkeypatch.setattr(experiments, "make_models", observed_models)
    result = experiments.compare_cross_validation(texts, labels, epochs=2, folds=3)
    assert result["n_samples"] == 12 and result["n_folds"] == 3
    assert len(records) == 9
    for name, model, fitting_texts, y in records:
        held_out = set(texts) - set(fitting_texts)
        assert len(held_out) == 4
        if name == "word_char_logreg":
            vocab = dict(model["features"].transformer_list)["word"].vocabulary_
            assert all(text.split()[0] not in vocab for text in held_out)
        else:
            X = FeatureExtractor().transform(fitting_texts)
            if name == "averaged_perceptron":
                np.testing.assert_allclose(model["scaler"].mean_, X.mean(axis=0))
            else:
                classifier = model["classifier"]
                np.testing.assert_allclose(classifier.scaler_.mean_,
                    np.log1p(X[classifier.fit_indices_]).mean(axis=0))
                assert not set(classifier.fit_indices_) & set(classifier.calibration_indices_)
    # Three models see the same outer training examples in each fold.
    for i in range(0, len(records), 3):
        assert records[i][2] == records[i+1][2] == records[i+2][2]
    for model in result["models"].values():
        for metric in model.values():
            assert metric["mean"] == pytest.approx(np.mean(metric["fold_scores"]))
            assert metric["std"] == pytest.approx(np.std(metric["fold_scores"]))
    json.dumps(result)


def test_cross_validation_is_reproducible(corpus):
    assert experiments.compare_cross_validation(*corpus, epochs=2, folds=3) == experiments.compare_cross_validation(*corpus, epochs=2, folds=3)


@pytest.mark.parametrize("folds", [1, 0, 2.5, True, 7])
def test_invalid_or_underpopulated_folds(corpus, folds):
    with pytest.raises(ValueError):
        experiments.compare_cross_validation(*corpus, epochs=1, folds=folds)


def test_casing_checks_keep_fitted_models_frozen(corpus, monkeypatch, tmp_path):
    texts, y = corpus
    models = make_models(epochs=2)
    for model in models.values():
        model.fit(texts[:8], y[:8])
        def unexpected_fit(*args, **kwargs):
            raise AssertionError("Casing checks must not fit a model.")
        monkeypatch.setattr(model, "fit", unexpected_fit)
    result = experiments.run_capitalization_experiments(models, texts[8:], y[8:])
    for name, variant in result["variants"].items():
        assert set(variant["conditions"]) == {"original", "sentence_case", "capitalized_tokens"}
        assert variant["conditions"]["original"]["prediction_changes_vs_original"] == 0
        assert variant["conditions"]["original"]["confusion_matrix"] == experiments.evaluate_model(models[name], texts[8:], y[8:])["confusion_matrix"]
    assert all(m["prediction_changes_vs_original"] == 0 for m in result["variants"]["word_char_logreg"]["conditions"].values())
    out = tmp_path / "casing.png"
    experiments.plot_capitalization_robustness(result, out)
    assert out.stat().st_size > 0


def test_capitalized_tokens_preserve_noncase_characters():
    assert experiments._capitalized_tokens("you won't believe NASA's new-world, iPhone!") == "You Won't Believe NASA's New-world, IPhone!"
    original = "  you  won’t believe café’s ＮＡＳＡ\tnews! 🎉"
    assert experiments._capitalized_tokens(original).lower() == original.lower()


@pytest.mark.parametrize("texts,labels", [([], []), (["one", "two"], [0]), (["one", "two"], [0, 0])])
def test_experiments_reject_invalid_corpora(texts, labels):
    with pytest.raises(ValueError):
        experiments.compare_cross_validation(texts, labels, folds=2)
    with pytest.raises(ValueError):
        experiments.run_capitalization_experiments({}, texts, labels)
