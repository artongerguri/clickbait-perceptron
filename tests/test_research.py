"""Protect the experimental boundaries and the matched feature ablation."""

import numpy as np
import pytest

from src import research
from src.features import FeatureExtractor


@pytest.fixture
def corpus():
    texts = np.array([f"sample{i} You will love these {i} amazing ideas!" if i % 2
                      else f"sample{i} Council approves measure {i} after debate" for i in range(60)])
    return texts, np.array([i % 2 for i in range(60)])


def test_phrase_ablation_removes_both_columns_and_preserves_all_others(corpus):
    texts, _ = corpus
    extractor = FeatureExtractor()
    keep = [i for i, name in enumerate(extractor.feature_names)
            if name not in {"clickbait_phrase_count", "has_clickbait_phrase"}]
    actual = research._without_phrases(texts)
    assert actual.shape == (60, 30)
    np.testing.assert_array_equal(actual, extractor.transform(texts)[:, keep])


def test_lexicon_manifest_is_serializable_and_has_the_exact_phrase_list():
    import json
    from scripts.run_research import feature_provenance
    from src.features import CLICKBAIT_PHRASES
    manifest = feature_provenance()
    json.dumps(manifest)
    assert manifest["lexicons"]["CLICKBAIT_PHRASES"] == CLICKBAIT_PHRASES
    assert len(manifest["lexicons_sha256"]) == 64


def test_search_fits_every_representation_on_fitting_texts_only(monkeypatch, corpus):
    texts, labels = corpus
    fitting, calibration, development = research.split_three(labels)
    seen = []
    class ObservedRepresentation:
        def fit_transform(self, inputs, y=None):
            seen.append(set(inputs))
            return self.transform(inputs)
        def transform(self, inputs):
            return np.array([int(text.split()[0][6:]) for text in inputs], dtype=float).reshape(-1, 1)
    monkeypatch.setattr(research, "make_representation", lambda name: ObservedRepresentation())
    record = research.run_search(texts, labels, epoch_budgets=(1, 2))
    assert len(record["candidates"]) == 20
    assert len(seen) == 5
    for fitting_texts in seen:
        assert fitting_texts == set(texts[fitting])
        assert not fitting_texts & set(texts[calibration])
        assert not fitting_texts & set(texts[development])


def test_selection_uses_f1_then_documented_tie_breaks():
    def row(name, f1, balanced=False, width=32, epochs=30):
        return {"representation": name, "development": {"f1": f1},
                "balanced": balanced, "n_features": width, "epochs": epochs}
    best = row("z", 0.7, True)
    assert research.choose_candidate([row("a", 0.6), best]) is best
    ordinary = row("z", 0.7)
    assert research.choose_candidate([best, ordinary]) is ordinary
    small = row("small", 0.7, width=30)
    assert research.choose_candidate([ordinary, small]) is small


def test_nested_selection_never_receives_outer_validation(monkeypatch, corpus):
    texts, labels = corpus
    seen = []
    def search(inputs, y, **kwargs):
        seen.append(set(inputs))
        return {"selected": {"representation": "log_engineered", "balanced": False, "epochs": 1}}
    original = research.fit_selected_and_evaluate
    def evaluate(inputs, y, heldout, heldout_y, candidate, **kwargs):
        assert set(inputs) == seen[-1]
        assert not set(inputs) & set(heldout)
        return original(inputs, y, heldout, heldout_y, candidate, **kwargs)
    monkeypatch.setattr(research, "run_search", search)
    monkeypatch.setattr(research, "fit_selected_and_evaluate", evaluate)
    result = research.run_nested_validation(texts, labels, folds=2, epoch_budgets=(1,))
    assert len(seen) == len(result["folds"]) == 2
    assert sum(row["outer_validation"]["samples"] for row in result["folds"]) == len(texts)


def test_tfidf_vocabulary_and_scaler_are_fit_on_fitting_partition(corpus):
    texts, labels = corpus
    fitting, calibration, development = research.split_three(labels)
    transformer = research.make_representation("hybrid")
    transformer.fit(texts[fitting], labels[fitting])
    branches = dict(transformer.transformer_list)
    vocabulary = dict(branches["tfidf"].transformer_list)["word"].vocabulary_
    assert all(f"sample{i}" in vocabulary for i in fitting)
    assert all(f"sample{i}" not in vocabulary for i in np.r_[calibration, development])
    expected = np.log1p(FeatureExtractor().transform(texts[fitting])).mean(axis=0)
    np.testing.assert_allclose(branches["custom"]["scale"].mean_, expected)
