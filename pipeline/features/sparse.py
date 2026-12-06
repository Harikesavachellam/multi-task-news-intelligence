"""Sparse count features: Bag-of-Words and TF-IDF.

Both produce a document-term matrix; the difference is what a cell holds.
BoW stores a raw count, so a word appearing 40 times in a long article
dominates. TF-IDF divides that count by how common the word is across the
whole corpus, so terms that appear everywhere ("said", "year") are pushed
toward zero and discriminative terms are pushed up.

That is the entire reason TF-IDF beats BoW by roughly four accuracy points
on this corpus (0.785 vs 0.743, see artifacts/classification/ml/metrics.json)
-- news vocabulary is dominated by a shared journalistic register, and
TF-IDF is what removes it.
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from pipeline import config


def build_bow(
    max_features: int = config.BOW_MAX_FEATURES,
    ngram_range: tuple[int, int] = config.BOW_NGRAM_RANGE,
    min_df: int = config.BOW_MIN_DF,
) -> CountVectorizer:
    """Bag-of-Words vectoriser.

    Text passed to this must already be lowercased and stopword-filtered by
    ``clean_for_bow``; the vectoriser's own ``lowercase``/``stop_words``
    options are left off so that all cleaning lives in one auditable place.
    """
    return CountVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        lowercase=False,
        dtype=np.int32,
    )


def build_tfidf(
    max_features: int = config.TFIDF_MAX_FEATURES,
    ngram_range: tuple[int, int] = config.TFIDF_NGRAM_RANGE,
    min_df: int = config.TFIDF_MIN_DF,
    sublinear_tf: bool = config.TFIDF_SUBLINEAR_TF,
) -> TfidfVectorizer:
    """TF-IDF vectoriser.

    ``sublinear_tf`` replaces the raw count with 1 + log(count). Without it a
    2,000-word article overwhelms a 300-word one purely on length.
    """
    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=sublinear_tf,
        lowercase=False,
    )


def top_terms_per_class(
    vectoriser, matrix, labels, top_n: int = 15
) -> dict[str, list[tuple[str, float]]]:
    """Highest mean TF-IDF terms for each class.

    Used by the EDA step and as a sanity check on the whole pipeline: if the
    top terms for ``sports`` are not sporting words, something upstream in
    cleaning or labelling is wrong, and no amount of model tuning will fix it.
    """
    vocabulary = np.array(vectoriser.get_feature_names_out())
    results: dict[str, list[tuple[str, float]]] = {}

    for label in sorted(set(labels)):
        mask = np.asarray([lab == label for lab in labels])
        if not mask.any():
            continue
        # .mean(axis=0) on a sparse matrix returns a np.matrix; asarray+ravel
        # flattens it back to a plain 1-D array.
        means = np.asarray(matrix[mask].mean(axis=0)).ravel()
        order = means.argsort()[::-1][:top_n]
        results[label] = [
            (str(vocabulary[i]), float(means[i])) for i in order
        ]

    return results
