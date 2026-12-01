"""Lightweight text preprocessing for clickbait headlines.

Design note
-----------
Keep original casing, punctuation, and emoji so each representation can decide
which cues to use. Lexical matching uses a separate lowercase view; TF-IDF
lowercases inside its vectorizers. Training-only feasibility experiments found
no clear benefit from stripping emoji or lowercasing every engineered input.
Capitalization ablations explicitly measure the remaining style sensitivity.
"""

from __future__ import annotations

import re
import unicodedata

# A word is a maximal run of letters/digits plus a few intra-word symbols
# (apostrophes for "you'll", hyphens for "game-changing"). Emoji and stray
# punctuation are handled separately by the feature extractor.
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:['\-][A-Za-z0-9]+)*")

# NFKC leaves typographic apostrophes unchanged. Canonicalize these variants so
# contractions match the same tokens and lexical phrases as straight quotes.
_APOSTROPHE_TRANSLATION = str.maketrans({
    "\u2018": "'",  # left single quotation mark
    "\u2019": "'",  # right single quotation mark
    "\u201b": "'",  # single high-reversed-9 quotation mark
    "\u02bc": "'",  # modifier letter apostrophe
})


def normalize_unicode(text: str) -> str:
    """Apply NFKC and canonicalize apostrophes for consistent lexical matching."""
    return unicodedata.normalize("NFKC", text).translate(_APOSTROPHE_TRANSLATION)


def clean(text: str) -> str:
    """Trim surrounding whitespace and collapse internal runs of whitespace.

    Casing and punctuation are intentionally preserved, with typographic
    apostrophes represented by their ASCII equivalent.
    """
    text = normalize_unicode(str(text))
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text: str) -> list[str]:
    """Split a headline into case-preserving word tokens."""
    return _WORD_RE.findall(clean(text))


def tokenize_lower(text: str) -> list[str]:
    """Lowercased tokens, for case-insensitive lexical matching."""
    return [t.lower() for t in tokenize(text)]


def normalized_text_lower(text: str) -> str:
    """A cleaned, lowercased string, for phrase/substring lexicon matching."""
    return clean(text).lower()
