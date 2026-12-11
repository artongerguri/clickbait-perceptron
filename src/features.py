"""Engineered lexical & stylistic features for clickbait detection.

This module builds a compact set of named numeric features, each encoding a
linguistic cue. These cues support inspection of the fitted linear model at a
higher level than individual word/ngram coefficients. Their standardized weights
describe conditional contributions within that model: correlated cues can share
or redistribute weight, so coefficients are not causal effects or unique
measures of a cue's importance.

Feature families
----------------
1.  Numeric / listicle cues  — "17 Things ...", years, digit counts.
2.  Reader address           — second-/first-person pronouns.
3.  Forward reference         — demonstratives + "here" (cataphora).
4.  Clickbait phrase lexicon  — curated multi-word triggers.
5.  Interrogative structure   — question marks, question-word / auxiliary onset.
6.  Hyperbole                 — superlatives + intensifiers.
7.  Punctuation / style       — "!", "?", "...", quotes, colons.
8.  Length                    — word/char counts, average & long-word ratio.
9.  Capitalization            — title-case ratio, ALL-CAPS tokens.
10. Informal register         — internet slang (AF, OMG, WTF ...).
11. Affect                    — small positive/negative lexicons.
12. Function words            — stopword ratio (phrasal vs. headline-ese).
"""

from __future__ import annotations

import re

import numpy as np

from .preprocessing import clean, _WORD_RE

# --------------------------------------------------------------------------- #
# Lexicons                                                                    #
# --------------------------------------------------------------------------- #

SECOND_PERSON = {
    "you", "your", "yours", "yourself", "yourselves",
    "you'll", "you're", "you've", "you'd", "u", "ur",
}
FIRST_PERSON = {
    "i", "we", "my", "our", "me", "us", "mine", "ours", "myself", "ourselves",
    "i'm", "we're", "i've", "we've", "i'll", "we'll",
}
DEMONSTRATIVES = {"this", "that", "these", "those"}
FORWARD_REF = DEMONSTRATIVES | {"here", "such"}

QUESTION_WORDS = {"who", "what", "when", "where", "why", "how", "which", "whose", "whom"}
AUX_STARTERS = {
    "can", "could", "will", "would", "should", "shall", "do", "does", "did",
    "are", "is", "am", "was", "were", "have", "has", "had", "must", "may", "might",
}

INTENSIFIERS = {
    "literally", "actually", "totally", "seriously", "completely", "absolutely",
    "insanely", "ridiculously", "extremely", "incredibly", "really", "super",
    "utterly", "downright", "undeniably", "perfectly", "entirely", "wildly",
    "unbelievably", "surprisingly",
}
SUPERLATIVES = {
    "best", "worst", "most", "least", "greatest", "biggest", "smallest",
    "cutest", "funniest", "craziest", "hottest", "ever", "ultimate", "perfect",
    "hardest", "easiest", "coolest", "weirdest", "scariest", "saddest",
    "tallest", "shortest", "longest", "largest", "highest", "lowest",
    "oldest", "youngest", "newest", "latest", "earliest", "fastest", "slowest",
    "strongest", "weakest", "richest", "poorest", "cheapest", "safest",
    "happiest", "smartest", "prettiest", "ugliest", "strangest", "wildest",
}

SLANG = {
    "af", "omg", "wtf", "lol", "tbh", "yolo", "ftw", "lmao", "smh", "idk",
    "nsfw", "bae", "fomo", "fml", "irl", "rofl", "imo", "af's",
}

POSITIVE_WORDS = {
    "amazing", "awesome", "incredible", "perfect", "beautiful", "hilarious",
    "adorable", "stunning", "epic", "gorgeous", "genius", "brilliant",
    "heartwarming", "cute", "love", "lovely", "wonderful", "magical", "sweet",
    "inspiring", "flawless", "delicious", "iconic", "legendary",
}
NEGATIVE_WORDS = {
    "shocking", "heartbreaking", "terrifying", "horrifying", "awkward", "cringe",
    "hate", "crazy", "insane", "fail", "disgusting", "creepy", "worst",
    "embarrassing", "painful", "tragic", "disturbing", "scary", "sad", "brutal",
}

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "of", "to", "in", "on", "for", "with",
    "at", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "it", "its", "you", "your", "we", "our",
    "they", "their", "he", "she", "his", "her", "do", "does", "did", "will",
    "would", "can", "could", "should", "about", "into", "than", "then", "so",
    "if", "when", "while", "all", "some", "no", "not",
}

# Fixed manual hypotheses, with undocumented original construction/source.
# See results/feature_provenance.json and docs/methodology.md. A frozen list
# identifies the evaluated rules; it cannot establish historical independence.
# Matched at word boundaries after lowercasing.
# Each distinct trigger contributes at most once, even if it appears repeatedly.
CLICKBAIT_PHRASES = [
    "will make you", "won't believe", "wont believe", "you need to",
    "need to know", "here's", "here is", "here are", "this is why",
    "the reason", "reasons why", "reasons", "things that", "things you",
    "things only", "what happens when", "what happened", "that will",
    "that prove", "that are too real", "too real", "ways to", "can you guess",
    "can we guess", "we know", "based on your", "based on the", "according to",
    "of all time", "right now", "that happened", "literally just",
    "blow your mind", "melt your heart", "should you", "which ", "that made",
    "in order of", "ranked", "that'll", "you probably", "you should",
    "that only", "tweets that", "pictures that", "photos that", "ever",
]

# Preserve trailing whitespace in entries such as "which ": that trigger needs
# a following space, while boundaries prevent "ever" matching inside "every".
_CLICKBAIT_PHRASE_PATTERNS = [
    re.compile(
        r"(?<!\w)" + re.escape(phrase)
        + (r"(?!\w)" if not phrase[-1].isspace() else "")
    )
    for phrase in CLICKBAIT_PHRASES
]

_YEAR_RE = re.compile(r"\b(?:19|20)\d{2}\b")
_ELLIPSIS_RE = re.compile(r"\.\.\.|…")
_DOUBLE_QUOTE_RE = re.compile(r'["“”]')


class FeatureExtractor:
    """Extract 32 named cues, sharing tokenization and counts within each post."""

    @property
    def feature_names(self) -> list[str]:
        return list(self.extract_one(""))

    @property
    def n_features(self) -> int:
        return len(self.feature_names)

    def extract_one(self, headline: str) -> dict[str, float]:
        text = clean(headline)
        tokens = _WORD_RE.findall(text)
        # Keep the original tokens for capitalization and use lowercase for word lists.
        lower = [token.lower() for token in tokens]
        n = len(tokens)
        first = lower[0] if n else ""
        second_person = sum(token in SECOND_PERSON for token in lower)
        phrases = sum(pattern.search(text.lower()) is not None
                      for pattern in _CLICKBAIT_PHRASE_PATTERNS)
        capitals = sum(token.isupper() and len(token) >= 2 for token in tokens)
        alpha = [token for token in tokens if token[:1].isalpha()]
        values = {
            "starts_with_number": bool(tokens and tokens[0].isdigit()),
            "contains_number": any(char.isdigit() for char in text),
            "number_token_count": sum(token.isdigit() for token in tokens),
            "contains_year": bool(_YEAR_RE.search(text)),
            "second_person_count": second_person,
            "has_second_person": second_person > 0,
            "first_person_count": sum(token in FIRST_PERSON for token in lower),
            "demonstrative_count": sum(token in DEMONSTRATIVES for token in lower),
            "has_forward_reference": any(token in FORWARD_REF for token in lower),
            "clickbait_phrase_count": phrases,
            "has_clickbait_phrase": phrases > 0,
            "is_question": text.endswith("?"),
            "starts_with_question_word": first in QUESTION_WORDS,
            "starts_with_auxiliary": first in AUX_STARTERS,
            "superlative_count": sum(token in SUPERLATIVES for token in lower),
            "intensifier_count": sum(token in INTENSIFIERS for token in lower),
            "exclamation_count": text.count("!"),
            "question_mark_count": text.count("?"),
            "has_ellipsis": bool(_ELLIPSIS_RE.search(text)),
            "double_quote_count": len(_DOUBLE_QUOTE_RE.findall(text)),
            "has_colon": ":" in text,
            "word_count": n,
            "char_count": len(text),
            "avg_word_length": sum(map(len, tokens)) / n if n else 0,
            "long_word_ratio": sum(len(token) > 6 for token in tokens) / n if n else 0,
            "title_case_ratio": sum(token[0].isupper() for token in alpha) / len(alpha) if alpha else 0,
            "all_caps_word_count": capitals,
            "all_caps_ratio": capitals / n if n else 0,
            "slang_count": sum(token in SLANG for token in lower),
            "positive_word_count": sum(token in POSITIVE_WORDS for token in lower),
            "negative_word_count": sum(token in NEGATIVE_WORDS for token in lower),
            "stopword_ratio": sum(token in STOPWORDS for token in lower) / n if n else 0,
        }
        return {name: float(value) for name, value in values.items()}

    def transform(self, headlines) -> np.ndarray:
        # Dictionary order keeps each feature name aligned with its matrix column.
        rows = [list(self.extract_one(headline).values()) for headline in headlines]
        return np.asarray(rows, dtype=float).reshape(-1, self.n_features)

    __call__ = transform
