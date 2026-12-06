"""Text cleaning (spec section 2, "Text Cleaning (common for all tasks)").

Two cleaning levels exist, and the split between them is the important idea:

``clean_text``      Conservative. Strips markup, URLs and control characters
                    but keeps casing, punctuation and sentence boundaries.
                    Used for NER, summarization and every transformer, all of
                    which depend on that information -- lowercasing an article
                    destroys the main signal a NER model has for finding a
                    proper noun.

``clean_for_bow``   Aggressive. Lowercases, strips punctuation and digits, and
                    removes stopwords. Used only for the Bag-of-Words and
                    TF-IDF representations, where those tokens are noise.

Applying the aggressive version everywhere is the most common preprocessing
mistake in this kind of project; keeping the two apart is why NER and
classification can share one pipeline without hurting each other.
"""

from __future__ import annotations

import html
import re

# --- patterns, compiled once at import ------------------------------------

_HTML_TAG = re.compile(r"<[^>]+>")
_URL = re.compile(r"https?://\S+|www\.\S+")
_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.]+\b")

# Emoji and pictographs. Four ranges cover everything that realistically
# appears in news copy; a blanket "strip all non-ASCII" would also destroy
# accented names such as Beyonce or Zurich, which NER needs.
_EMOJI = re.compile(
    "["
    "\U0001F300-\U0001F9FF"   # symbols, pictographs, emoticons
    "\U0001FA00-\U0001FAFF"   # extended-A
    "\U00002600-\U000027BF"   # misc symbols and dingbats
    "\U0001F1E6-\U0001F1FF"   # regional indicators (flags)
    "]+",
    flags=re.UNICODE,
)

# Control characters other than tab and newline.
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Smart quotes and dashes -> ASCII equivalents, so the same word does not get
# two vocabulary entries depending on which quote style the writer used.
_UNICODE_PUNCT = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u2028": " ", "\u2029": " ",
}

_WHITESPACE = re.compile(r"\s+")
_NON_ALPHA = re.compile(r"[^a-z\s]")

# A compact English stopword list. Deliberately inlined rather than pulled
# from NLTK so the pipeline has one fewer download step and the exact list is
# visible and auditable in the repository.
STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at be
because been before being below between both but by can't cannot could
couldn't did didn't do does doesn't doing don't down during each few for from
further had hadn't has hasn't have haven't having he he'd he'll he's her here
here's hers herself him himself his how how's i i'd i'll i'm i've if in into
is isn't it it's its itself let's me more most mustn't my myself no nor not of
off on once only or other ought our ours ourselves out over own same shan't
she she'd she'll she's should shouldn't so some such than that that's the
their theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was wasn't we
we'd we'll we're we've were weren't what what's when when's where where's
which while who who's whom why why's with won't would wouldn't you you'd
you'll you're you've your yours yourself yourselves
""".split())


def normalise_whitespace(text: str) -> str:
    """Collapse every run of whitespace to a single space and trim."""
    return _WHITESPACE.sub(" ", text).strip()


def clean_text(text: object) -> str:
    """Conservative clean: keeps case, punctuation and sentence structure.

    Use for NER, summarization and all transformer inputs.
    """
    if not isinstance(text, str):
        return ""

    # Unescape first: "&lt;p&gt;" must become "<p>" before tags are stripped,
    # otherwise escaped markup survives the tag regex.
    text = html.unescape(text)
    text = _HTML_TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = _EMOJI.sub(" ", text)
    text = _CONTROL.sub(" ", text)

    for source, target in _UNICODE_PUNCT.items():
        text = text.replace(source, target)

    return normalise_whitespace(text)


def clean_for_bow(text: object, remove_stopwords: bool = True) -> str:
    """Aggressive clean for sparse count features: lowercase, letters only.

    Use for Bag-of-Words and TF-IDF. Never use for NER or a transformer.
    """
    cleaned = clean_text(text).lower()
    cleaned = _NON_ALPHA.sub(" ", cleaned)
    tokens = cleaned.split()

    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]

    # Single characters left behind by punctuation removal carry no meaning.
    tokens = [t for t in tokens if len(t) > 1]
    return " ".join(tokens)


def simple_tokenise(text: str, lowercase: bool = True) -> list[str]:
    """Whitespace-and-punctuation tokeniser for the from-scratch DL models.

    The custom BiLSTM models cannot use a transformer's subword tokeniser --
    they own their vocabulary -- so they need a deterministic tokeniser that
    behaves identically at training time and at inference time. This is it,
    and the app's ``src/contracts.py`` mirrors it exactly.
    """
    cleaned = clean_text(text)
    if lowercase:
        cleaned = cleaned.lower()
    return re.findall(r"[a-zA-Z0-9']+|[^\sa-zA-Z0-9]", cleaned)
