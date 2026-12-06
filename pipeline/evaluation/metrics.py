"""Metric functions shared by every evaluation path (spec section 5).

Centralised on purpose. The comparison table only means something if every
row was produced the same way, and the fastest way to get a meaningless
table is to score one model with scikit-learn, another with seqeval and a
third with a hand-rolled function that rounds differently.

* classification -- accuracy, macro/weighted precision, recall, F1
* NER            -- entity-level P/R/F1, exact span match
* summarization  -- ROUGE-1/2/L, re-exported from the extractive baseline
"""

from __future__ import annotations

from collections import defaultdict

from pipeline.data.bio_tags import bio_to_spans
from pipeline.models.summarization.baseline_extractive import rouge_scores

__all__ = [
    "classification_metrics",
    "entity_metrics",
    "rouge_scores",
    "mean_rouge",
]


def classification_metrics(y_true, y_pred) -> dict:
    """Accuracy plus macro and weighted averages.

    Macro and weighted are both reported because they disagree sharply on
    this corpus and the gap is itself a finding: weighted F1 near 0.78 with
    macro F1 near 0.63 says the model is good at the common categories and
    poor at the rare ones.
    """
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        f1_score,
        precision_score,
        recall_score,
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        ),
        "per_class": classification_report(
            y_true, y_pred, output_dict=True, zero_division=0
        ),
    }


def entity_metrics(true_tag_sequences, predicted_tag_sequences) -> dict:
    """Entity-level precision / recall / F1 with exact span matching.

    This is what ``seqeval`` computes, implemented here so the pipeline does
    not depend on it. An entity counts as correct only when its start, its
    end and its type all match. Token-level accuracy is deliberately not
    reported as the headline number: around 85% of tokens are ``O``, so a
    model that predicted ``O`` everywhere would score 0.85 and find nothing.
    """
    counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )

    for true_tags, predicted_tags in zip(
        true_tag_sequences, predicted_tag_sequences
    ):
        tokens = [str(i) for i in range(len(true_tags))]
        gold = {
            (start, end, label)
            for _, label, start, end in bio_to_spans(tokens, true_tags)
        }
        found = {
            (start, end, label)
            for _, label, start, end in bio_to_spans(tokens, predicted_tags)
        }

        for span in found & gold:
            counts[span[2]]["tp"] += 1
        for span in found - gold:
            counts[span[2]]["fp"] += 1
        for span in gold - found:
            counts[span[2]]["fn"] += 1

    per_type, totals = {}, {"tp": 0, "fp": 0, "fn": 0}
    for label, c in sorted(counts.items()):
        per_type[label] = _prf(c)
        for key in totals:
            totals[key] += c[key]

    return {"micro": _prf(totals), "per_type": per_type}


def _prf(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "support": tp + fn,
    }


def mean_rouge(predictions, references) -> dict[str, float]:
    """Mean ROUGE-1/2/L over a list of (prediction, reference) pairs."""
    totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for prediction, reference in zip(predictions, references):
        scores = rouge_scores(prediction, reference)
        for key in totals:
            totals[key] += scores[key]

    n = max(1, len(list(predictions)))
    return {f"mean_{k}": v / n for k, v in totals.items()}
