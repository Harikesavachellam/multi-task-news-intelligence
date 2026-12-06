"""Feature representations: BoW, TF-IDF and Word2Vec (spec section 2)."""

from pipeline.features.sparse import build_bow, build_tfidf, top_terms_per_class
from pipeline.features.word2vec import (
    Word2VecVectoriser,
    train_word2vec,
    load_word2vec,
)

__all__ = [
    "build_bow",
    "build_tfidf",
    "top_terms_per_class",
    "Word2VecVectoriser",
    "train_word2vec",
    "load_word2vec",
]
