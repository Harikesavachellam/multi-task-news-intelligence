"""Classical ML baselines for classification (spec section 4.1 [1]).

This is the file that answers the specification's feature-representation
question, because it is the only place where the same classifier is trained
three times on three different views of the same text:

    BoW      sparse counts            50k columns
    TF-IDF   sparse, frequency-scaled 50k columns
    Word2Vec dense, learned semantics 200 columns

Holding the classifier fixed and varying only the representation is what
makes the comparison mean anything. Varying both at once -- which is the easy
mistake -- tells you nothing about either.

Run it:

    python -m pipeline.models.classification.train_ml --nrows 20000
    python -m pipeline.models.classification.train_ml            # full run

Without gensim installed the Word2Vec arm is skipped and the run continues
with BoW and TF-IDF, reporting the omission rather than crashing.

One result from this grid is worth having an answer ready for, because
``feature_representation_comparison.png`` makes it obvious: TF-IDF clearly
helps LinearSVC and logistic regression, and clearly *hurts* Naive Bayes
(macro F1 around 0.59 on BoW against 0.36 on TF-IDF). That is not noise.
Multinomial Naive Bayes is a model of integer counts drawn from a
multinomial distribution; TF-IDF replaces those counts with fractional,
corpus-rescaled weights, so the likelihood it computes no longer matches
how the features were generated. Margin-based and linear models have no
such assumption and simply benefit from the better-scaled features.

So "TF-IDF beats BoW" is only true per classifier. The pairing matters as
much as the representation, which is the real lesson of running the grid
rather than a single configuration.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
from joblib import dump                  # noqa: E402
from sklearn.linear_model import LogisticRegression   # noqa: E402
from sklearn.metrics import (            # noqa: E402
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.naive_bayes import MultinomialNB         # noqa: E402
from sklearn.pipeline import Pipeline                 # noqa: E402
from sklearn.svm import LinearSVC                     # noqa: E402

from pipeline import config                           # noqa: E402
from pipeline.data.cleaning import clean_for_bow      # noqa: E402
from pipeline.data.dataset import build_splits, clean_frame, load_raw  # noqa: E402
from pipeline.features.sparse import build_bow, build_tfidf            # noqa: E402

OUT_DIR = config.OUTPUT_DIR / "models" / "classification" / "ml"


def _representations(max_features: int):
    """The three feature views the specification asks us to compare."""
    views = {
        "BoW": lambda: build_bow(max_features=max_features),
        "TFIDF": lambda: build_tfidf(max_features=max_features),
    }

    if importlib.util.find_spec("gensim") is not None:
        from pipeline.features.word2vec import Word2VecVectoriser

        views["Word2Vec"] = lambda: Word2VecVectoriser(idf_weighted=True)
    else:
        print("  note: gensim is not installed, skipping the Word2Vec arm")

    return views


def _classifiers(seed: int):
    """One linear, one margin-based, one probabilistic.

    Naive Bayes is restricted to the sparse representations: it models
    counts, and multinomial likelihoods are undefined for the negative
    values a Word2Vec vector contains. Pairing it with dense embeddings is
    a classic silent failure -- scikit-learn raises, or worse, you shift the
    features to be non-negative and report a meaningless number.
    """
    return {
        # No n_jobs: the default lbfgs solver is single-threaded anyway, and
        # scikit-learn 1.8+ warns that the argument has no effect.
        "LogisticRegression": lambda: LogisticRegression(
            max_iter=1000, random_state=seed,
        ),
        # The default max_iter of 1000 is not enough for a 50k-feature BoW
        # matrix -- liblinear stops short and warns. 5000 converges.
        "LinearSVC": lambda: LinearSVC(max_iter=5000, random_state=seed),
        "NaiveBayes": lambda: MultinomialNB(),
    }


def _is_compatible(representation: str, classifier: str) -> bool:
    return not (classifier == "NaiveBayes" and representation == "Word2Vec")


def train_and_compare(
    splits, max_features: int, seed: int = config.RANDOM_SEED
) -> dict:
    """Fit every compatible (representation, classifier) pair."""
    train, val = splits["train"], splits["val"]

    print("Preparing text (aggressive clean for sparse features)")
    x_train = train["body_clean"].map(clean_for_bow).tolist()
    x_val = val["body_clean"].map(clean_for_bow).tolist()
    y_train = train["category"].tolist()
    y_val = val["category"].tolist()

    representations = _representations(max_features)
    classifiers = _classifiers(seed)

    results: dict[str, dict] = {}
    fitted: dict[str, Pipeline] = {}

    for rep_name, make_rep in representations.items():
        for clf_name, make_clf in classifiers.items():
            if not _is_compatible(rep_name, clf_name):
                continue

            name = f"{rep_name}_{clf_name}"
            print(f"  training {name} ...", end=" ", flush=True)
            started = time.perf_counter()

            model = Pipeline([
                ("features", make_rep()),
                ("classifier", make_clf()),
            ])
            model.fit(x_train, y_train)
            predictions = model.predict(x_val)
            elapsed = time.perf_counter() - started

            results[name] = {
                "representation": rep_name,
                "classifier": clf_name,
                "accuracy": float(accuracy_score(y_val, predictions)),
                "macro_f1": float(
                    f1_score(y_val, predictions, average="macro",
                             zero_division=0)
                ),
                "weighted_f1": float(
                    f1_score(y_val, predictions, average="weighted",
                             zero_division=0)
                ),
                "train_seconds": round(elapsed, 1),
            }
            fitted[name] = model
            print(
                f"acc {results[name]['accuracy']:.4f}  "
                f"macro-F1 {results[name]['macro_f1']:.4f}  "
                f"({elapsed:.0f}s)"
            )

    return {"results": results, "fitted": fitted,
            "x_val": x_val, "y_val": y_val}


def _plot_feature_comparison(results: dict) -> None:
    """Grouped bars: representation on the x axis, classifier as the series.

    This single chart is the deliverable for "analyse the impact of these
    representations on model performance".
    """
    representations = sorted({r["representation"] for r in results.values()})
    classifiers = sorted({r["classifier"] for r in results.values()})

    width = 0.8 / max(1, len(classifiers))
    positions = np.arange(len(representations))

    figure, axis = plt.subplots(figsize=(9, 5))
    for index, classifier in enumerate(classifiers):
        heights = [
            results.get(f"{rep}_{classifier}", {}).get("macro_f1", 0.0)
            for rep in representations
        ]
        axis.bar(positions + index * width, heights, width, label=classifier)

    axis.set_xticks(positions + width * (len(classifiers) - 1) / 2,
                    representations)
    axis.set_ylabel("macro F1 (validation)")
    axis.set_title("Feature representation vs classifier")
    axis.legend()
    axis.grid(axis="x", visible=False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "feature_representation_comparison.png"
    figure.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(figure)
    print(f"  figure -> {path}")


def _plot_confusion(y_true, y_pred, labels, name: str) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    figure, axis = plt.subplots(figsize=(9, 8))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    axis.set_title(f"Confusion matrix (row-normalised) -- {name}")
    axis.grid(False)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "confusion_matrix.png"
    figure.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(figure)
    print(f"  figure -> {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--max-features", type=int,
                        default=config.TFIDF_MAX_FEATURES)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw(args.csv, nrows=args.nrows)
    frame, _ = clean_frame(raw)
    splits = build_splits(frame)
    print(
        f"{len(splits['train']):,} train / {len(splits['val']):,} val / "
        f"{len(splits['test']):,} test\n"
    )

    outcome = train_and_compare(splits, args.max_features)
    results = outcome["results"]
    if not results:
        print("No models were trained.")
        return 1

    best_name = max(results, key=lambda k: results[k]["macro_f1"])
    best_model = outcome["fitted"][best_name]
    print(f"\nBest on validation: {best_name}")

    _plot_feature_comparison(results)

    labels = sorted(set(outcome["y_val"]))
    _plot_confusion(
        outcome["y_val"], best_model.predict(outcome["x_val"]),
        labels, best_name,
    )

    # Test set is touched exactly once, by the winner only. Scoring every
    # candidate on test and then reporting the best of those would turn the
    # test set into a second validation set and overstate the result.
    test = splits["test"]
    x_test = test["body_clean"].map(clean_for_bow).tolist()
    y_test = test["category"].tolist()
    test_predictions = best_model.predict(x_test)

    report = {
        "best_pipeline_name": best_name,
        "validation_summary_metrics": {
            k: {m: v[m] for m in ("accuracy", "macro_f1", "weighted_f1")}
            for k, v in results.items()
        },
        "feature_representation_note": (
            "Same classifier, three representations. Any difference in score "
            "is attributable to the representation alone."
        ),
        "test_metrics_best_model_only": {
            "accuracy": float(accuracy_score(y_test, test_predictions)),
            "macro_f1": float(
                f1_score(y_test, test_predictions, average="macro",
                         zero_division=0)
            ),
        },
        "detailed_test_classification_report": classification_report(
            y_test, test_predictions, output_dict=True, zero_division=0
        ),
    }

    for name, model in outcome["fitted"].items():
        dump(model, OUT_DIR / f"{name}_pipeline.joblib")
    dump(best_model, OUT_DIR / "best_model.joblib")

    label_map = {label: index for index, label in enumerate(labels)}
    (OUT_DIR / "label_map.json").write_text(
        json.dumps(label_map, indent=4), encoding="utf-8"
    )
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=4), encoding="utf-8"
    )

    print(f"\nArtifacts -> {OUT_DIR}")
    print(
        f"Test accuracy ({best_name}): "
        f"{report['test_metrics_best_model_only']['accuracy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
