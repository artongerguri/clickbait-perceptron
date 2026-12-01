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


def make_models(epochs=30, seed=42):
    """Return fresh estimators so every fold fits its own transformations."""
    def features():
        return FunctionTransformer(FeatureExtractor().transform)

    def tfidf(**kwargs):
        return TfidfVectorizer(lowercase=True, strip_accents="unicode",
                               max_features=20000, sublinear_tf=True, **kwargs)

    return {
        "averaged_perceptron": Pipeline([
            ("features", features()), ("scaler", StandardScaler()),
            ("classifier", AveragedPerceptron(max_epochs=epochs, random_state=seed)),
        ]),
        "tuned_perceptron": Pipeline([
            ("features", features()),
            ("classifier", F1TunedPerceptron(max_epochs=epochs, random_state=seed)),
        ]),
        "word_char_logreg": Pipeline([
            ("features", FeatureUnion([
                ("word", tfidf(ngram_range=(1, 2))),
                ("char", tfidf(analyzer="char_wb", ngram_range=(3, 5))),
            ])),
            ("classifier", LogisticRegression(C=1.0, max_iter=1000,
                solver="liblinear", class_weight="balanced", random_state=seed)),
        ]),
    }
