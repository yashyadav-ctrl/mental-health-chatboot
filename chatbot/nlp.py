"""
NLP utilities: preprocessing text for intent classification.
"""

import re
from typing import List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


# Ensure required NLTK resources are available (downloads if missing)
def _ensure_nltk_resources() -> None:
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("tokenizers/punkt_tab", "punkt_tab"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


_ensure_nltk_resources()

_lemmatizer = WordNetLemmatizer()
_stop_words = set(stopwords.words("english"))


def normalize_text(text: str) -> str:
    """Lowercase and remove non-letter characters (keep spaces)."""
    if not text:
        return ""
    text = text.lower().strip()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize_text(text: str) -> List[str]:
    """Tokenize normalized text."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    return word_tokenize(normalized)


def preprocess_text(text: str, remove_stopwords: bool = True) -> str:
    """
    Full preprocessing pipeline:
    - normalize (lowercase, remove symbols)
    - tokenize
    - remove stopwords (optional, but skipped for very short texts)
    - lemmatize
    Returns a space-separated processed string.
    """
    tokens = tokenize_text(text)
    # For very short inputs, keep stopwords to preserve meaning (e.g., "hi", "hello")
    if len(tokens) <= 2:
        remove_stopwords = False
    processed = []
    for token in tokens:
        if remove_stopwords and token in _stop_words:
            continue
        lemma = _lemmatizer.lemmatize(token)
        if lemma:
            processed.append(lemma)
    return " ".join(processed)
