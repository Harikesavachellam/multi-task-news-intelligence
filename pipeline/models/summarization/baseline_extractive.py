"""Extractive summarization baseline (spec section 4.3 [1]).

Two scorers are implemented and compared:

``tfidf``     Score each sentence by the sum of its words' TF-IDF weights,
              normalised by length, and keep the top k. Cheap and strong.

``textrank``  Build a graph whose nodes are sentences and whose edge weights
              are cosine similarities, then run PageRank. A sentence is
              important when it resembles many other important sentences.
              Slower, and on news copy usually a wash -- news is written
              with the key facts in the opening sentences, so position is
              already most of the signal.

Both are genuinely extractive: every output sentence appears verbatim in
the source. That is the honest ceiling of this family, and it is why the
extractive ROUGE-1 of 0.17 is not embarrassing but structural -- the
reference "summary" is a headline, and headlines are written, not copied.

Run it:

    python -m pipeline.models.summarization.baseline_extractive --limit 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pipeline import config
from pipeline.data.dataset import clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "models" / "summarization" / "extractive"

# Split on sentence-final punctuation followed by whitespace and a capital.
# Deliberately simple: a spaCy sentencizer is better but pulls a heavy
# dependency into a baseline whose whole point is being cheap.
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'])")


def split_sentences(text: str, min_words: int = 4) -> list[str]:
    """Split into sentences, dropping fragments too short to be useful."""
    pieces = [piece.strip() for piece in _SENTENCE.split(text) if piece.strip()]
    return [p for p in pieces if len(p.split()) >= min_words]


def summarise_tfidf(
    text: str,
    top_k: int = config.EXTRACTIVE["top_k_sentences"],
    max_words: int = config.EXTRACTIVE["max_words"],
    length_normalise: bool = False,
) -> str:
    """Pick the k highest-scoring sentences, returned in original order.

    ``length_normalise`` divides a sentence's score by its term count. It
    sounds like the fairer choice -- an unnormalised sum rewards a sentence
    simply for being long -- but it measurably hurts here, roughly halving
    ROUGE-1. Against a headline reference, longer sentences really are
    better: they carry more of the words the headline reuses. So the
    default is the unnormalised sum, which is also what produced the 0.170
    recorded in artifacts/summarization/extractive/metrics.json.

    The flag is kept because the normalised variant is the right default on
    genuine multi-sentence summarization, and the difference is a concrete
    illustration that a metric has to match the task.
    """
    sentences = split_sentences(text)
    if len(sentences) <= top_k:
        return " ".join(sentences)[: max_words * 8]

    vectoriser = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = vectoriser.fit_transform(sentences)

    scores = np.asarray(matrix.sum(axis=1)).ravel()
    if length_normalise:
        scores = scores / np.maximum(1, (matrix != 0).sum(axis=1).A1)

    chosen = sorted(scores.argsort()[::-1][:top_k])
    return _truncate(" ".join(sentences[i] for i in chosen), max_words)


def summarise_textrank(
    text: str,
    top_k: int = config.EXTRACTIVE["top_k_sentences"],
    max_words: int = config.EXTRACTIVE["max_words"],
    damping: float = 0.85,
    iterations: int = 30,
) -> str:
    """PageRank over a sentence-similarity graph."""
    sentences = split_sentences(text)
    if len(sentences) <= top_k:
        return " ".join(sentences)[: max_words * 8]

    matrix = TfidfVectorizer(stop_words="english").fit_transform(sentences)
    similarity = cosine_similarity(matrix)
    np.fill_diagonal(similarity, 0.0)

    row_sums = similarity.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    transition = similarity / row_sums

    n = len(sentences)
    rank = np.full(n, 1.0 / n)
    for _ in range(iterations):
        rank = (1 - damping) / n + damping * (transition.T @ rank)

    chosen = sorted(rank.argsort()[::-1][:top_k])
    return _truncate(" ".join(sentences[i] for i in chosen), max_words)


def _truncate(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words])


# --------------------------------------------------------------------------
# ROUGE
# --------------------------------------------------------------------------

def rouge_scores(prediction: str, reference: str) -> dict[str, float]:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1, implemented directly.

    Written out rather than imported so the metric is inspectable and the
    pipeline has one fewer dependency. ``rouge_score`` agrees with this to
    within rounding on ordinary text.
    """
    predicted = prediction.lower().split()
    actual = reference.lower().split()
    if not predicted or not actual:
        return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

    return {
        "rouge1": _ngram_f1(predicted, actual, 1),
        "rouge2": _ngram_f1(predicted, actual, 2),
        "rougeL": _lcs_f1(predicted, actual),
    }


def _ngram_f1(predicted: list[str], actual: list[str], n: int) -> float:
    from collections import Counter

    def grams(tokens):
        return Counter(zip(*(tokens[i:] for i in range(n))))

    predicted_grams, actual_grams = grams(predicted), grams(actual)
    overlap = sum((predicted_grams & actual_grams).values())
    if not overlap:
        return 0.0

    precision = overlap / max(1, sum(predicted_grams.values()))
    recall = overlap / max(1, sum(actual_grams.values()))
    return 2 * precision * recall / (precision + recall)


def _lcs_f1(predicted: list[str], actual: list[str]) -> float:
    """F1 over the longest common subsequence length."""
    rows, columns = len(predicted), len(actual)
    # Two rolling rows instead of the full table: the articles here can run
    # to thousands of tokens and the full matrix is needlessly large.
    previous = [0] * (columns + 1)
    for i in range(1, rows + 1):
        current = [0] * (columns + 1)
        for j in range(1, columns + 1):
            if predicted[i - 1] == actual[j - 1]:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous = current

    lcs = previous[columns]
    if not lcs:
        return 0.0
    precision, recall = lcs / rows, lcs / columns
    return 2 * precision * recall / (precision + recall)


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate(frame, method: str, limit: int) -> dict:
    summarise = (
        summarise_textrank if method == "textrank" else summarise_tfidf
    )
    subset = frame.head(limit)

    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    examples = []

    for index, row in enumerate(subset.itertuples(), start=1):
        prediction = summarise(row.body_clean)
        scores = rouge_scores(prediction, row.headline_clean)
        for key in totals:
            totals[key] += scores[key]
        if len(examples) < 20:
            examples.append({
                "reference_headline": row.headline_clean,
                "generated_summary": prediction,
                "rouge1": round(scores["rouge1"], 4),
            })
        if index % 500 == 0:
            print(f"  {index:,} articles")

    n = max(1, len(subset))
    return {
        "method": method,
        "articles": len(subset),
        "mean_rouge1": totals["rouge1"] / n,
        "mean_rouge2": totals["rouge2"] / n,
        "mean_rougeL": totals["rougeL"] / n,
        "examples": examples,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--method", choices=["tfidf", "textrank", "both"],
                        default="both")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows or 20_000))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    methods = (["tfidf", "textrank"] if args.method == "both"
               else [args.method])
    results = {}
    for method in methods:
        print(f"Scoring {method}")
        results[method] = evaluate(frame, method, args.limit)
        print(
            f"  ROUGE-1 {results[method]['mean_rouge1']:.4f}  "
            f"ROUGE-2 {results[method]['mean_rouge2']:.4f}  "
            f"ROUGE-L {results[method]['mean_rougeL']:.4f}"
        )

    best = max(results, key=lambda k: results[k]["mean_rouge1"])
    (OUT_DIR / "metrics.json").write_text(
        json.dumps({
            "best_method": best,
            **{k: {m: v[m] for m in
                   ("mean_rouge1", "mean_rouge2", "mean_rougeL", "articles")}
               for k, v in results.items()},
        }, indent=4),
        encoding="utf-8",
    )
    (OUT_DIR / "config.json").write_text(
        json.dumps({
            "model_type": f"extractive_{best}",
            "top_k_sentences": config.EXTRACTIVE["top_k_sentences"],
            "max_words": config.EXTRACTIVE["max_words"],
            "sentence_segmenter": "regex",
        }, indent=4),
        encoding="utf-8",
    )

    with (OUT_DIR / "example_summaries.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["reference_headline", "generated_summary", "rouge1"],
        )
        writer.writeheader()
        writer.writerows(results[best]["examples"])

    print(f"\nBest: {best}")
    print(f"Artifacts -> {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
