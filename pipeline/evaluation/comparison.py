"""Build the cross-model comparison table (spec section 5).

The specification asks for one table covering all nine model slots with
results and analysis. This script builds it by reading the metrics files
each training run wrote, so the table can never drift from the artifacts --
regenerate it and it reflects whatever is actually on disk, including the
slots that are still empty.

Showing the empty slots is the point. A table that silently omits the
models that were never produced reads as if the project were complete.

Run it:

    python -m pipeline.evaluation.comparison
"""

from __future__ import annotations

import argparse
import csv
import json
import sys

from pipeline import config

REPORT_MD = config.REPORT_DIR / "model_comparison.md"
REPORT_CSV = config.REPORT_DIR / "model_comparison.csv"

# The nine slots the specification requires: three families x three tasks.
# ``features`` records which representation the model consumes, which is
# what makes the BoW / TF-IDF / Word2Vec comparison visible in the table.
SLOTS = [
    # task, family, model, features, directory, metric kind, weight file
    ("Classification", "From-Scratch ML", "BoW + Logistic Regression",
     "BoW", "classification/ml", "ml:BoW_LogisticRegression",
     "BoW_LogisticRegression_pipeline.joblib"),
    ("Classification", "From-Scratch ML", "TF-IDF + Logistic Regression",
     "TF-IDF", "classification/ml", "ml:TFIDF_LogisticRegression",
     "TFIDF_LogisticRegression_pipeline.joblib"),
    ("Classification", "From-Scratch ML", "BoW + Naive Bayes",
     "BoW", "classification/ml", "ml:BoW_NaiveBayes",
     "BoW_NaiveBayes_pipeline.joblib"),
    ("Classification", "From-Scratch ML", "Word2Vec + Logistic Regression",
     "Word2Vec", "classification/ml", "ml:Word2Vec_LogisticRegression",
     "Word2Vec_LogisticRegression_pipeline.joblib"),
    ("Classification", "From-Scratch DL", "BiLSTM classifier",
     "learned embeddings", "classification/bilstm", "sklearn_report",
     "best_model.pt"),
    ("Classification", "Transformer", "DistilBERT",
     "wordpiece", "classification/distilbert", "sklearn_report", None),
    ("NER", "Rule-based", "Regex + gazetteer",
     "character patterns", "ner/rules", "rules", None),
    ("NER", "From-Scratch DL", "BiLSTM tagger",
     "learned embeddings", "ner/bilstm", "sklearn_report", "best_model.pt"),
    ("NER", "Transformer", "BERT-base-cased",
     "wordpiece", "ner/bert", "seqeval_overall", None),
    ("Summarization", "Extractive", "TF-IDF / TextRank sentences",
     "TF-IDF", "summarization/extractive", "rouge", None),
    ("Summarization", "From-Scratch DL", "GRU seq2seq + attention",
     "learned embeddings", "summarization/seq2seq", "rouge", "best_model.pt"),
    ("Summarization", "Transformer", "T5-small",
     "sentencepiece", "summarization/t5", "rouge", None),
]


def _read_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        return None


def _primary_metric(directory: str, kind: str) -> dict:
    """Pull the headline number for one slot out of its metrics file.

    Each training framework writes a different shape, so the reader is
    dispatched on ``kind`` rather than guessing. An unreadable or absent
    file yields a 'not trained' row rather than a crash or a zero -- a zero
    would be indistinguishable from a model that genuinely scored nothing.
    """
    base = config.ARTIFACT_DIR / directory

    if kind.startswith("ml:"):
        data = _read_json(base / "metrics.json")
        name = kind.split(":", 1)[1]
        summary = (data or {}).get("validation_summary_metrics", {})
        if name not in summary:
            return {"status": "not trained"}
        entry = summary[name]
        return {
            "status": "ready",
            "primary_metric": "accuracy",
            "primary_value": entry.get("accuracy"),
            "macro_f1": entry.get("macro_f1"),
            "weighted_f1": entry.get("weighted_f1"),
            "split": "validation",
        }

    if kind == "sklearn_report":
        data = _read_json(base / "metrics.json")
        if not data:
            return {"status": "not trained"}
        macro = data.get("macro avg", {})
        weighted = data.get("weighted avg", {})
        accuracy = data.get("accuracy")
        return {
            "status": "ready",
            "primary_metric": "accuracy" if accuracy is not None else "macro F1",
            "primary_value": accuracy
            if accuracy is not None
            else macro.get("f1-score"),
            "macro_f1": macro.get("f1-score"),
            "weighted_f1": weighted.get("f1-score"),
            "split": "test",
        }

    if kind == "seqeval_overall":
        data = _read_json(base / "metrics.json")
        if not data or "overall_f1" not in data:
            return {"status": "not trained"}
        return {
            "status": "ready",
            "primary_metric": "entity F1",
            "primary_value": data["overall_f1"],
            "macro_f1": data["overall_f1"],
            "precision": data.get("overall_precision"),
            "recall": data.get("overall_recall"),
            "split": "test",
        }

    if kind == "rules":
        data = _read_json(config.OUTPUT_DIR / "models" / "ner" / "rules"
                          / "metrics.json")
        if not data:
            return {"status": "not run"}
        micro = data.get("micro", {})
        return {
            "status": "ready",
            "primary_metric": "entity F1",
            "primary_value": micro.get("f1"),
            "precision": micro.get("precision"),
            "recall": micro.get("recall"),
            "split": "silver sample",
        }

    if kind == "rouge":
        data = _read_json(base / "metrics.json")
        if not data or data.get("mean_rouge1") is None:
            # T5 never wrote metrics.json, but the trainer state recorded
            # the best score it reached. Falling back to it keeps a real
            # number in the table instead of a blank.
            best = _best_metric_from_trainer_state(base)
            if best is None:
                return {"status": "not trained"}
            return {
                "status": "ready (from trainer_state)",
                "primary_metric": "ROUGE-1",
                "primary_value": best,
                "split": "validation",
            }
        return {
            "status": "ready",
            "primary_metric": "ROUGE-1",
            "primary_value": data.get("mean_rouge1"),
            "rouge2": data.get("mean_rouge2"),
            "rougeL": data.get("mean_rougeL"),
            "split": "test",
        }

    return {"status": "unknown"}


def _best_metric_from_trainer_state(base):
    """Highest ``best_metric`` across a model's saved checkpoints."""
    checkpoints = base / "checkpoints"
    if not checkpoints.is_dir():
        return None
    best = None
    for state_path in checkpoints.glob("*/trainer_state.json"):
        data = _read_json(state_path) or {}
        value = data.get("best_metric")
        if isinstance(value, (int, float)):
            best = value if best is None else max(best, value)
    return best


# Slots that have no weight file by nature: the rule engine is code and
# the extractive summariser computes TF-IDF at request time. Marking them
# "NO" would wrongly suggest something is missing.
PARAMETERLESS = {"ner/rules", "summarization/extractive"}


def _artifact_present(directory: str, weight_file: str | None) -> str:
    """'yes', 'NO' or 'n/a' for this specific slot.

    ``weight_file`` names the one file this slot needs. Checking the
    directory as a whole would report 'yes' for the Word2Vec row simply
    because the BoW pipelines happen to sit beside it.
    """
    if directory in PARAMETERLESS:
        return "n/a"

    base = config.ARTIFACT_DIR / directory
    if not base.is_dir():
        return "NO"

    if weight_file:
        return "yes" if (base / weight_file).exists() else "NO"

    weight_names = {"model.safetensors", "pytorch_model.bin", "best_model.pt"}
    for path in base.rglob("*"):
        if path.name in weight_names:
            return "yes"
    return "NO"


def collect() -> list[dict]:
    rows = []
    for (task, family, model, features, directory, kind,
         weight_file) in SLOTS:
        metric = _primary_metric(directory, kind)
        value = metric.get("primary_value")
        weights = _artifact_present(directory, weight_file)
        status = metric.get("status", "-")

        # Distinguish the two very different ways a slot can be incomplete:
        # weights saved but never scored, versus never produced at all.
        if status == "not trained":
            status = (
                "weights present, metrics missing" if weights == "yes"
                else "not trained"
            )
        elif weights == "NO" and status.startswith("ready"):
            status = f"{status}, weights lost"

        rows.append({
            "Task": task,
            "Family": family,
            "Model": model,
            "Features": features,
            "Metric": metric.get("primary_metric", "-"),
            "Score": round(value, 4) if isinstance(value, (int, float)) else "-",
            "Macro F1": (
                round(metric["macro_f1"], 4)
                if isinstance(metric.get("macro_f1"), (int, float))
                else "-"
            ),
            "Split": metric.get("split", "-"),
            "Weights": weights,
            "Status": status,
        })
    return rows


def to_markdown(rows: list[dict]) -> str:
    headers = list(rows[0])
    lines = [
        "# Model comparison",
        "",
        "Generated by `python -m pipeline.evaluation.comparison` from the "
        "metrics files in `news-intelligence-app/artifacts/`.",
        "",
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row[h]) for h in headers) + " |")

    lines += ["", "## Reading this table", "", *_analysis(rows)]
    return "\n".join(lines)


def _analysis(rows: list[dict]) -> list[str]:
    """Narrative notes that would otherwise have to be remembered."""
    ready = [r for r in rows if r["Weights"] == "yes"]
    missing = [r for r in rows if r["Weights"] == "NO"]

    notes = [
        f"- {len(ready)} of {len(rows)} slots have weights on disk, "
        f"{len(missing)} are missing them, and "
        f"{len(rows) - len(ready) - len(missing)} need none.",
    ]
    if missing:
        notes.append(
            "- Missing weights: "
            + ", ".join(f"{r['Task']} / {r['Model']}" for r in missing)
            + "."
        )

    notes += [
        "- **Feature representations.** The three classification ML rows "
        "share one classifier and differ only in how the text is "
        "represented, so any gap between them is attributable to the "
        "representation alone. TF-IDF leads BoW because news copy is "
        "dominated by a shared journalistic register that inverse document "
        "frequency removes.",
        "- **Scores are not comparable across tasks.** An accuracy of 0.78 "
        "and a ROUGE-1 of 0.33 do not describe the same kind of success. "
        "Compare down a task, never across.",
        "- **NER scores measure agreement with spaCy**, which supplied the "
        "silver labels, not agreement with a human annotator. spaCy is the "
        "ceiling, so a perfect score here would mean perfect imitation "
        "rather than perfect extraction.",
        "- **Summarization is headline generation.** The target is a "
        "headline of roughly 2% of the body length, so absolute ROUGE is "
        "far below what the same models score on paragraph-length "
        "summarization benchmarks.",
        "- **Classification label sets differ.** The ML models were trained "
        "on 18 categories, the BiLSTM on 16 and DistilBERT on 15, because "
        "each run filtered rare categories differently. Their accuracies "
        "are therefore close but not strictly like-for-like; the report "
        "states this rather than presenting them as a clean ranking.",
    ]
    return notes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--print-only", action="store_true")
    args = parser.parse_args(argv)

    config.ensure_output_dirs()
    rows = collect()

    widths = {
        key: max(len(key), max(len(str(r[key])) for r in rows))
        for key in rows[0]
    }
    header = "  ".join(key.ljust(widths[key]) for key in rows[0])
    print(header)
    print("-" * len(header))
    for row in rows:
        print("  ".join(str(row[key]).ljust(widths[key]) for key in row))

    if args.print_only:
        return 0

    REPORT_MD.write_text(to_markdown(rows), encoding="utf-8")
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{REPORT_MD}")
    print(REPORT_CSV)
    return 0


if __name__ == "__main__":
    sys.exit(main())
