"""Extractive summarizer -- model family [1] for the summarization task.

Splits the article into sentences, scores each by its summed TF-IDF weight, and
keeps the top k in their original order, subject to a word budget.

This is a corrected version of the module that shipped with the trained
artifacts. The original accumulated its word count with ``wc += len(words)``
where ``words`` was never defined, so it raised ``NameError`` on any article
with more than ``top_k`` sentences -- which is essentially every article. The
line now uses the sentence's own length.

spaCy is used only for sentence segmentation, via a blank pipeline with the
rule-based sentencizer, so no language model download is required.
"""

from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

_NLP = None

_SENT_FALLBACK = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def _nlp():
    """Lazily build the blank spaCy pipeline with a sentencizer."""
    global _NLP
    if _NLP is None:
        import spacy

        nlp = spacy.blank("en")
        nlp.add_pipe("sentencizer")
        nlp.max_length = 2_000_000
        _NLP = nlp
    return _NLP


def split_sentences(text: str) -> list[str]:
    """Sentence-split with spaCy, falling back to a regex if spaCy is missing."""
    if not isinstance(text, str) or not text.strip():
        return []
    try:
        doc = _nlp()(text)
        sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
    except Exception:  # noqa: BLE001 - fall back rather than fail the request
        sentences = [s.strip() for s in _SENT_FALLBACK.split(text) if s.strip()]
    return sentences


def _score(sentences: list[str]) -> np.ndarray:
    """Summed TF-IDF weight per sentence; falls back to document order."""
    vectorizer = TfidfVectorizer(stop_words=list(ENGLISH_STOP_WORDS), lowercase=True)
    try:
        matrix = vectorizer.fit_transform(sentences)
        return np.asarray(matrix.sum(axis=1)).ravel()
    except ValueError:
        # Every sentence was stop words only -- prefer earlier sentences.
        return np.arange(len(sentences), 0, -1, dtype=np.float32)


def generate_summary(text: str, top_k: int = 2, max_words: int = 75) -> str:
    """Return an extractive summary of ``text``."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= top_k:
        return " ".join(sentences)

    scores = _score(sentences)
    top_k = max(1, min(top_k, len(sentences)))
    top_indices = np.argpartition(scores, -top_k)[-top_k:]

    selected: list[str] = []
    word_count = 0
    for idx in sorted(top_indices):
        sentence = sentences[idx]
        length = len(sentence.split())
        if selected and word_count + length > max_words:
            break
        selected.append(sentence)
        word_count += length  # the fix: was `len(words)`, an undefined name

    if not selected:
        selected = [sentences[int(np.argmax(scores))]]
    return " ".join(selected)


def generate_summaries_batch(
    texts, top_k: int = 2, max_words: int = 75, batch_size: int = 256
) -> list[str]:
    """Summarize many articles, reusing one spaCy pipe for segmentation."""
    clean = [t if isinstance(t, str) else "" for t in texts]
    try:
        docs = _nlp().pipe(clean, batch_size=batch_size)
        sentence_lists = [
            [s.text.strip() for s in doc.sents if s.text.strip()] for doc in docs
        ]
    except Exception:  # noqa: BLE001
        sentence_lists = [split_sentences(t) for t in clean]

    out = []
    for sentences in sentence_lists:
        if not sentences:
            out.append("")
            continue
        if len(sentences) <= top_k:
            out.append(" ".join(sentences))
            continue
        scores = _score(sentences)
        k = max(1, min(top_k, len(sentences)))
        chosen = sorted(np.argpartition(scores, -k)[-k:])
        selected, word_count = [], 0
        for idx in chosen:
            length = len(sentences[idx].split())
            if selected and word_count + length > max_words:
                break
            selected.append(sentences[idx])
            word_count += length
        out.append(" ".join(selected) if selected else sentences[0])
    return out


def top_sentences(text: str, top_k: int = 3) -> list[tuple[str, float]]:
    """(sentence, score) pairs for the highest-scoring sentences, for the UI."""
    sentences = split_sentences(text)
    if not sentences:
        return []
    scores = _score(sentences)
    order = np.argsort(scores)[::-1][:top_k]
    return [(sentences[i], float(scores[i])) for i in order]
