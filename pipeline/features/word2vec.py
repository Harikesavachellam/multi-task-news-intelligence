"""Word2Vec document vectors -- the third feature representation.

This is the representation the spec asks for alongside BoW and TF-IDF, and
it is fundamentally different from both. BoW and TF-IDF are *sparse* and
*lexical*: 50,000 columns, one per vocabulary term, and "car" and "automobile"
are as unrelated as "car" and "yoghurt". Word2Vec is *dense* and *semantic*:
200 columns learned from which words share contexts, so "car" and
"automobile" end up near each other in the space.

The practical consequence on this corpus is a real trade-off rather than a
clean win. Averaging word vectors into a document vector throws away word
order and, more importantly, lets 800 common words drown out the handful of
rare words that actually identify the category. So Word2Vec typically trails
TF-IDF on long-article topic classification while generalising better to
vocabulary the training set never saw. Being able to explain *why* the
expected winner loses is the point of running all three.

``Word2VecVectoriser`` implements scikit-learn's fit/transform interface, so
it drops into exactly the same ``Pipeline`` as ``CountVectorizer`` and
``TfidfVectorizer`` -- the three-way comparison then differs by one line.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from pipeline import config

_GENSIM_HINT = (
    "Word2Vec needs gensim. Install it with:  pip install gensim\n"
    "Everything else in the pipeline runs without it."
)


def _require_gensim():
    """Import gensim lazily with a readable error.

    Lazy because gensim pulls in a heavy SciPy stack that the EC2 serving
    box does not need -- only the training machine does.
    """
    try:
        from gensim.models import Word2Vec
    except ImportError as exc:                      # pragma: no cover
        raise ImportError(_GENSIM_HINT) from exc
    return Word2Vec


def train_word2vec(
    tokenised_docs,
    vector_size: int = config.WORD2VEC_DIM,
    window: int = config.WORD2VEC_WINDOW,
    min_count: int = config.WORD2VEC_MIN_COUNT,
    epochs: int = config.WORD2VEC_EPOCHS,
    sg: int = config.WORD2VEC_SG,
    workers: int = config.WORD2VEC_WORKERS,
    seed: int = config.RANDOM_SEED,
):
    """Train Word2Vec on the corpus itself.

    Training on PENS rather than loading pretrained GloVe is the better
    choice here: news copy is full of entity names and domain terms that a
    general-purpose embedding either lacks or has learned in a different
    sense. The spec allows either.

    ``sg=1`` selects skip-gram over CBOW. Skip-gram handles infrequent words
    better, and this corpus is full of them -- every company and player name
    is rare.

    Only the training split should ever be passed in. Fitting embeddings on
    validation or test text is a subtle form of leakage.
    """
    Word2Vec = _require_gensim()
    return Word2Vec(
        sentences=list(tokenised_docs),
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        epochs=epochs,
        sg=sg,
        workers=workers,
        seed=seed,
    )


def load_word2vec(path: str | Path):
    """Load a model saved by ``gensim``."""
    Word2Vec = _require_gensim()
    return Word2Vec.load(str(path))


class Word2VecVectoriser:
    """Turn documents into fixed-length dense vectors by averaging.

    Parameters
    ----------
    model:
        A trained gensim ``Word2Vec``. If None, ``fit`` trains one.
    idf_weighted:
        When True, each word vector is weighted by its inverse document
        frequency before averaging. This is the standard fix for plain
        averaging's main weakness -- that frequent, uninformative words
        contribute as much as rare, discriminative ones -- and it usually
        recovers a couple of accuracy points at almost no cost.
    tokeniser:
        Callable mapping a string to a list of tokens. Defaults to the same
        ``clean_for_bow`` + split used by the sparse features, so the three
        representations see identical text and the comparison stays fair.
    """

    def __init__(
        self,
        model=None,
        idf_weighted: bool = True,
        tokeniser=None,
        vector_size: int = config.WORD2VEC_DIM,
    ) -> None:
        self.model = model
        self.idf_weighted = idf_weighted
        self.vector_size = vector_size
        self._idf: dict[str, float] = {}

        if tokeniser is None:
            from pipeline.data.cleaning import clean_for_bow

            def tokeniser(text: str) -> list[str]:
                return clean_for_bow(text).split()

        self.tokeniser = tokeniser

    # -- scikit-learn interface -------------------------------------------

    def fit(self, documents, y=None) -> "Word2VecVectoriser":
        """Train the embedding (if needed) and compute IDF weights."""
        tokenised = [self.tokeniser(doc) for doc in documents]

        if self.model is None:
            self.model = train_word2vec(
                tokenised, vector_size=self.vector_size
            )
        self.vector_size = self.model.wv.vector_size

        if self.idf_weighted:
            self._idf = self._compute_idf(tokenised)

        return self

    def transform(self, documents) -> np.ndarray:
        """Map each document to one averaged vector."""
        if self.model is None:
            raise RuntimeError("call fit() before transform()")

        keyed = self.model.wv
        output = np.zeros((len(documents), self.vector_size), dtype=np.float32)

        for row, document in enumerate(documents):
            vectors, weights = [], []
            for token in self.tokeniser(document):
                if token not in keyed:
                    continue                 # below min_count, or unseen
                vectors.append(keyed[token])
                weights.append(self._idf.get(token, 1.0))

            if not vectors:
                continue                     # leave the all-zero row

            output[row] = np.average(
                np.asarray(vectors, dtype=np.float32),
                axis=0,
                weights=np.asarray(weights, dtype=np.float32),
            )

        return output

    def fit_transform(self, documents, y=None) -> np.ndarray:
        return self.fit(documents, y).transform(documents)

    def get_params(self, deep: bool = True) -> dict:
        """Present for scikit-learn ``Pipeline`` compatibility."""
        return {
            "idf_weighted": self.idf_weighted,
            "vector_size": self.vector_size,
        }

    def set_params(self, **params) -> "Word2VecVectoriser":
        for key, value in params.items():
            setattr(self, key, value)
        return self

    # -- internals ---------------------------------------------------------

    @staticmethod
    def _compute_idf(tokenised_docs: list[list[str]]) -> dict[str, float]:
        """Smoothed IDF: log(N / (1 + df)) + 1, never negative."""
        n_docs = max(1, len(tokenised_docs))
        document_frequency: dict[str, int] = {}

        for tokens in tokenised_docs:
            for token in set(tokens):
                document_frequency[token] = document_frequency.get(token, 0) + 1

        return {
            token: float(np.log(n_docs / (1 + df)) + 1.0)
            for token, df in document_frequency.items()
        }
