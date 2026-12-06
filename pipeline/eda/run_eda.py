"""Exploratory data analysis for all three tasks (spec section 3).

Run it with:

    python -m pipeline.eda.run_eda                 # full dataset
    python -m pipeline.eda.run_eda --nrows 20000   # quick pass

Every figure lands in ``outputs/eda/`` as a PNG and every number used in the
write-up lands in ``outputs/reports/eda_summary.json``, so the report quotes
a file rather than a remembered figure.

The four sections follow the specification directly:

* classification  -- category balance, article length by category, the terms
                     TF-IDF considers most characteristic of each category
* NER             -- entity-type distribution and entity density
* summarization   -- body vs headline length, and the compression ratio
* overall         -- vocabulary size, most frequent unigrams and bigrams
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import matplotlib

# Agg renders to a file with no display attached. Set before pyplot is
# imported, otherwise a headless EC2 box or a plain terminal run crashes.
matplotlib.use("Agg")

import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402

from pipeline import config              # noqa: E402
from pipeline.data.cleaning import clean_for_bow   # noqa: E402
from pipeline.data.dataset import clean_frame, load_raw   # noqa: E402
from pipeline.features.sparse import build_tfidf, top_terms_per_class  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# One accent colour throughout; categorical hues are only used where the
# categories themselves are the subject of the chart.
ACCENT = "#2f6f9f"


def _save(figure, name: str) -> str:
    """Write a figure to outputs/eda and close it."""
    config.ensure_output_dirs()
    path = config.EDA_DIR / name
    figure.savefig(path)
    plt.close(figure)
    print(f"  figure -> {path.name}")
    return str(path)


# --------------------------------------------------------------------------
# 1. Classification-focused EDA
# --------------------------------------------------------------------------

def classification_eda(frame: pd.DataFrame) -> dict:
    """Category balance, article length per category, characteristic terms."""
    print("Classification EDA")
    results: dict = {}

    counts = frame["category"].value_counts()
    results["category_counts"] = {k: int(v) for k, v in counts.items()}
    results["n_categories"] = int(counts.size)
    results["imbalance_ratio"] = round(
        float(counts.max() / max(1, counts.min())), 1
    )

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(counts.index, counts.values, color=ACCENT)
    axis.set_title(
        f"Article count per category  (n={len(frame):,}, "
        f"largest:smallest = {results['imbalance_ratio']}:1)"
    )
    axis.set_ylabel("articles")
    axis.tick_params(axis="x", rotation=45)
    for label in axis.get_xticklabels():
        label.set_horizontalalignment("right")
    _save(figure, "01_category_distribution.png")

    # Class imbalance is the headline finding of this whole section: it is
    # why macro-F1 and accuracy diverge so far for every classifier, and why
    # the rarest categories score near zero no matter which model is used.
    frame = frame.assign(word_count=frame["body_clean"].str.split().str.len())
    by_category = (
        frame.groupby("category")["word_count"]
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=False)
    )
    results["word_count_by_category"] = {
        str(k): {"mean": round(float(r["mean"]), 1),
                 "median": float(r["median"])}
        for k, r in by_category.iterrows()
    }
    results["word_count_overall"] = {
        "mean": round(float(frame["word_count"].mean()), 1),
        "median": float(frame["word_count"].median()),
        "p95": float(frame["word_count"].quantile(0.95)),
        "max": int(frame["word_count"].max()),
    }

    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(by_category.index, by_category["mean"], color=ACCENT)
    axis.set_title("Mean article length by category (words, after cleaning)")
    axis.set_xlabel("words")
    axis.invert_yaxis()
    _save(figure, "02_word_count_by_category.png")

    results["top_tfidf_terms"] = _tfidf_terms(frame)
    return results


def _tfidf_terms(frame: pd.DataFrame, sample_per_class: int = 400) -> dict:
    """Highest mean TF-IDF terms per category, plotted as a heatmap.

    Sampled per class rather than run on everything: the ranking stabilises
    well before a few hundred documents, and this keeps the whole EDA under
    a minute on a laptop.
    """
    # Sample by index rather than groupby.apply: apply over the grouping
    # column is deprecated in pandas 2.2+, and this is clearer anyway.
    picked = [
        group.sample(
            min(len(group), sample_per_class),
            random_state=config.RANDOM_SEED,
        ).index
        for _, group in frame.groupby("category", sort=True)
    ]
    sample = frame.loc[np.concatenate(picked)].reset_index(drop=True)

    texts = sample["body_clean"].map(clean_for_bow).tolist()
    labels = sample["category"].tolist()

    vectoriser = build_tfidf(max_features=20_000, ngram_range=(1, 1))
    matrix = vectoriser.fit_transform(texts)
    per_class = top_terms_per_class(vectoriser, matrix, labels, top_n=10)

    # Heatmap: categories down the side, their top terms across. Reading a
    # row tells you what the model keys on for that category; a row full of
    # generic words is a category the model will struggle with.
    categories = sorted(per_class)
    width = max(len(v) for v in per_class.values())
    grid = np.zeros((len(categories), width))
    annotations = []

    for row, category in enumerate(categories):
        terms = per_class[category]
        annotations.append([t for t, _ in terms] + [""] * (width - len(terms)))
        for column, (_, score) in enumerate(terms):
            grid[row, column] = score

    figure, axis = plt.subplots(figsize=(14, 0.52 * len(categories) + 2))
    axis.imshow(grid, aspect="auto", cmap="Blues")
    axis.set_yticks(range(len(categories)), categories)
    axis.set_xticks([])
    axis.set_title("Top TF-IDF terms per category (darker = higher score)")
    axis.grid(False)
    for row in range(len(categories)):
        for column in range(width):
            axis.text(
                column, row, annotations[row][column],
                ha="center", va="center", fontsize=7,
                color="black" if grid[row, column] < grid.max() * 0.6
                else "white",
            )
    _save(figure, "03_top_tfidf_terms_heatmap.png")

    return {k: [t for t, _ in v] for k, v in per_class.items()}


# --------------------------------------------------------------------------
# 2. NER-focused EDA
# --------------------------------------------------------------------------

def ner_eda(frame: pd.DataFrame) -> dict:
    """Entity density from the corpus, entity types from the tagged data.

    Two independent sources, because PENS gives us two different things:

    * the ``Title entity`` / ``Entity content`` columns ship entity *links*
      (surface form to canonical name) but no type labels, so they answer
      "how many entities does an article contain";
    * the per-type support counts saved in ``artifacts/ner/*/metrics.json``
      come from the spaCy-tagged corpus the models were trained on, so they
      answer "which types, and how often".
    """
    print("NER EDA")
    results: dict = {}

    counts = []
    for value in frame.get(config.COL_ENTITY_CONTENT, pd.Series(dtype=object)):
        counts.append(_count_entities(value))

    if counts:
        series = pd.Series(counts)
        results["entities_per_article"] = {
            "mean": round(float(series.mean()), 2),
            "median": float(series.median()),
            "max": int(series.max()),
            "articles_with_none": int((series == 0).sum()),
        }

        figure, axis = plt.subplots(figsize=(8, 4.5))
        axis.hist(series[series <= series.quantile(0.99)],
                  bins=40, color=ACCENT)
        axis.set_title("Linked entities per article (PENS annotations, 99th pct)")
        axis.set_xlabel("entities")
        axis.set_ylabel("articles")
        _save(figure, "04_entities_per_article.png")

    type_counts = _entity_type_support()
    if type_counts:
        results["entity_type_counts"] = type_counts
        order = sorted(type_counts.items(), key=lambda kv: kv[1], reverse=True)

        figure, axis = plt.subplots(figsize=(9, 5))
        axis.bar([k for k, _ in order], [v for _, v in order], color=ACCENT)
        axis.set_title("Entity mentions per type in the tagged corpus")
        axis.set_ylabel("mentions")
        axis.set_yscale("log")   # ORG/DATE outnumber LANGUAGE by ~1000x
        axis.tick_params(axis="x", rotation=45)
        for label in axis.get_xticklabels():
            label.set_horizontalalignment("right")
        _save(figure, "05_entity_type_distribution.png")

    results["entity_rich_examples"] = _entity_rich_examples(frame)
    return results


def _count_entities(value: object) -> int:
    """Count entries in a PENS entity cell, which holds a dict literal."""
    if not isinstance(value, str) or not value.strip():
        return 0
    try:
        import ast

        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return 0
    return len(parsed) if isinstance(parsed, dict) else 0


def _entity_type_support() -> dict[str, int]:
    """Per-type mention counts, read from the saved NER metrics."""
    path = config.ARTIFACT_DIR / "ner" / "bilstm" / "metrics.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {
        key: int(value["support"])
        for key, value in data.items()
        if isinstance(value, dict) and "support" in value
        and key in config.NER_ENTITY_TYPES
    }


def _entity_rich_examples(frame: pd.DataFrame, k: int = 3) -> list[dict]:
    """A few headlines carrying the most linked entities, for the report."""
    column = config.COL_TITLE_ENTITY
    if column not in frame.columns:
        return []
    scored = frame.assign(n=frame[column].map(_count_entities))
    top = scored.nlargest(k, "n")
    return [
        {"headline": str(row["headline_clean"])[:120],
         "n_entities": int(row["n"])}
        for _, row in top.iterrows()
    ]


# --------------------------------------------------------------------------
# 3. Summarization-focused EDA
# --------------------------------------------------------------------------

def summarization_eda(frame: pd.DataFrame) -> dict:
    """Body vs headline length, and the compression ratio.

    The compression ratio is the number that reframes the whole task. A
    headline is roughly 2% of the body, which is far beyond what is normally
    called summarization -- this is headline *generation*. It explains the
    low absolute ROUGE scores (0.17 extractive, 0.33 for T5): there is no
    way to preserve much n-gram overlap at that ratio, so those numbers are
    not comparable to ROUGE on CNN/DailyMail-style summarization.
    """
    print("Summarization EDA")

    body_words = frame["body_clean"].str.split().str.len()
    headline_words = frame["headline_clean"].str.split().str.len()
    ratio = (headline_words / body_words.replace(0, np.nan)).dropna()

    results = {
        "body_words": {
            "mean": round(float(body_words.mean()), 1),
            "median": float(body_words.median()),
            "p95": float(body_words.quantile(0.95)),
        },
        "headline_words": {
            "mean": round(float(headline_words.mean()), 1),
            "median": float(headline_words.median()),
            "p95": float(headline_words.quantile(0.95)),
        },
        "compression_ratio": {
            "mean": round(float(ratio.mean()), 4),
            "median": round(float(ratio.median()), 4),
        },
    }

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    axes[0].hist(body_words[body_words <= body_words.quantile(0.99)],
                 bins=50, color=ACCENT)
    axes[0].set_title("Article length (words)")
    axes[1].hist(headline_words[headline_words <= headline_words.quantile(0.99)],
                 bins=30, color=ACCENT)
    axes[1].set_title("Headline length (words)")
    axes[2].hist(ratio[ratio <= ratio.quantile(0.99)], bins=50, color=ACCENT)
    axes[2].set_title(
        f"Compression ratio  (median {results['compression_ratio']['median']:.1%})"
    )
    for axis in axes:
        axis.set_ylabel("articles")
    figure.suptitle("Summarization is really headline generation", y=1.02)
    _save(figure, "06_summarization_lengths.png")

    return results


# --------------------------------------------------------------------------
# 4. Overall text statistics
# --------------------------------------------------------------------------

def overall_eda(frame: pd.DataFrame, sample: int = 20_000) -> dict:
    """Vocabulary size and the most frequent unigrams and bigrams."""
    print("Overall text statistics")

    subset = frame["body_clean"]
    if len(subset) > sample:
        subset = subset.sample(sample, random_state=config.RANDOM_SEED)

    unigrams: Counter = Counter()
    bigrams: Counter = Counter()

    for text in subset:
        tokens = clean_for_bow(text).split()
        unigrams.update(tokens)
        bigrams.update(zip(tokens, tokens[1:]))

    results = {
        "sampled_documents": int(len(subset)),
        "vocabulary_size": len(unigrams),
        "vocabulary_size_min_df5": sum(1 for c in unigrams.values() if c >= 5),
        "total_tokens": int(sum(unigrams.values())),
        "top_unigrams": [[w, int(c)] for w, c in unigrams.most_common(25)],
        "top_bigrams": [
            [" ".join(b), int(c)] for b, c in bigrams.most_common(25)
        ],
    }

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, (title, pairs) in zip(
        axes,
        [("Top 20 unigrams", results["top_unigrams"][:20]),
         ("Top 20 bigrams", results["top_bigrams"][:20])],
    ):
        words = [p[0] for p in pairs][::-1]
        values = [p[1] for p in pairs][::-1]
        axis.barh(words, values, color=ACCENT)
        axis.set_title(f"{title} (stopwords removed)")
        axis.set_xlabel("occurrences")
    _save(figure, "07_top_ngrams.png")

    return results


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the full EDA suite.")
    parser.add_argument("--csv", default=None)
    parser.add_argument("--nrows", type=int, default=None,
                        help="read only the first N rows (development)")
    args = parser.parse_args(argv)

    config.ensure_output_dirs()

    print(f"Loading {args.csv or config.RAW_CSV}")
    raw = load_raw(args.csv, nrows=args.nrows)
    frame, cleaning_report = clean_frame(raw)
    print(f"  {len(frame):,} articles after cleaning\n")

    summary = {
        "rows_analysed": len(frame),
        "cleaning": cleaning_report,
        "classification": classification_eda(frame),
        "ner": ner_eda(frame),
        "summarization": summarization_eda(frame),
        "overall": overall_eda(frame),
    }

    path = config.REPORT_DIR / "eda_summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSummary -> {path}")
    print(f"Figures  -> {config.EDA_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
