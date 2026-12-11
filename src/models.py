"""The three final models, all accepting raw teaser text."""

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import FeatureExtractor
from .perceptron import AveragedPerceptron
from .threshold import F1TunedPerceptron


LABELS = {
    "averaged_perceptron": "Reference perceptron",
    "tuned_perceptron": "Log-scaled, F1-tuned perceptron",
    "word_char_logreg": "Balanced word + character LogReg",
}


def make_tfidf_features(word_only=False):
    """Fresh training-fitted vocabulary; shared by final and research pipelines."""
    def vectorizer(**kwargs):
        return TfidfVectorizer(lowercase=True, strip_accents="unicode",
                               max_features=20000, sublinear_tf=True, **kwargs)
    word = vectorizer(ngram_range=(1, 2))
    if word_only:
        return word
    # Word pairs capture short phrases. Character fragments capture shared spellings.
    return FeatureUnion([
        ("word", word),
        ("char", vectorizer(analyzer="char_wb", ngram_range=(3, 5))),
    ])


def make_models(epochs=30, seed=42):
    """Return fresh estimators so every fold fits its own transformations."""
    def features():
        return FunctionTransformer(FeatureExtractor().transform)

    return {
        "averaged_perceptron": Pipeline([
            ("features", features()), ("scaler", StandardScaler()),
            ("classifier", AveragedPerceptron(max_epochs=epochs, random_state=seed)),
        ]),
        # The tuned model fits its own scaler after setting aside calibration posts.
        "tuned_perceptron": Pipeline([
            ("features", features()),
            ("classifier", F1TunedPerceptron(max_epochs=epochs, random_state=seed)),
        ]),
        "word_char_logreg": Pipeline([
            ("features", make_tfidf_features()),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000,
                solver="liblinear", class_weight="balanced", random_state=seed)),
        ]),
    }
