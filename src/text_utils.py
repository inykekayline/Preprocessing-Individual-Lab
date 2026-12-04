"""Helpers for the text chapter: NLTK resources and the normalisation steps."""

from __future__ import annotations

import html
import re

import nltk

from src.config import RAW_DIR

NLTK_DIR = RAW_DIR / "nltk_data"
NLTK_RESOURCES = {
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
}


def ensure_nltk_data() -> None:
    """Download the NLTK resources used in the book into data/raw/nltk_data (once)."""
    NLTK_DIR.mkdir(parents=True, exist_ok=True)
    if str(NLTK_DIR) not in nltk.data.path:
        nltk.data.path.insert(0, str(NLTK_DIR))
    for package, resource in NLTK_RESOURCES.items():
        try:
            nltk.data.find(resource)
        except LookupError:
            nltk.download(package, download_dir=str(NLTK_DIR), quiet=True)


# Regular expressions for each normalisation step, applied in this order.
RE_URL = re.compile(r"https?://\S+|www\.\S+")
RE_HTML_TAG = re.compile(r"<[^>]+>")
RE_MENTION = re.compile(r"@\w+")
RE_HASHTAG = re.compile(r"#(\w+)")
# Keep letters, apostrophes inside words (don't, it's) and spaces. Digits are removed only
# when they stand alone (times, flight numbers, prices), not when part of a word such as "a320".
RE_STANDALONE_NUMBER = re.compile(r"\b\d+(?:[.,:/]\d+)*(?:am|pm|st|nd|rd|th|s|k|hr|hrs|h|min|mins)?\b")
RE_SPECIAL = re.compile(r"[^a-z0-9'\s]")
RE_STRAY_APOSTROPHE = re.compile(r"(?<![a-z])'|'(?![a-z])")
RE_SPACES = re.compile(r"\s+")


def lowercase(text: str) -> str:
    return text.lower()


def remove_html(text: str) -> str:
    """Decode HTML entities (&amp; -> &) and drop HTML tags."""
    return RE_HTML_TAG.sub(" ", html.unescape(text))


def remove_urls(text: str) -> str:
    return RE_URL.sub(" ", text)


def remove_mentions(text: str) -> str:
    return RE_MENTION.sub(" ", text)


def remove_hashtags(text: str) -> str:
    """Drop the # symbol but keep the word, because hashtags often carry the sentiment
    (#fail, #love, #customerservice)."""
    return RE_HASHTAG.sub(r" \1 ", text)


def remove_special_and_numbers(text: str) -> str:
    text = RE_STANDALONE_NUMBER.sub(" ", text)
    text = RE_SPECIAL.sub(" ", text)
    return RE_STRAY_APOSTROPHE.sub(" ", text)


def normalise_whitespace(text: str) -> str:
    return RE_SPACES.sub(" ", text).strip()


NORMALISATION_STEPS = [
    ("lowercase", lowercase),
    ("remove_html", remove_html),
    ("remove_urls", remove_urls),
    ("remove_mentions", remove_mentions),
    ("remove_hashtags", remove_hashtags),
    ("remove_special_and_numbers", remove_special_and_numbers),
    ("normalise_whitespace", normalise_whitespace),
]


def normalise(text: str) -> str:
    for _, step in NORMALISATION_STEPS:
        text = step(text)
    return text
