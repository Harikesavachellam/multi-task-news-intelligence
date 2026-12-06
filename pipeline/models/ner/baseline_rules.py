"""Score the rule-based NER baseline (spec section 4.2 [1]).

The rules themselves live in ``news-intelligence-app/src/rules_ner.py``,
not here, because the rule baseline is a *served* model -- the app runs it
whenever PyTorch is unavailable. Duplicating the patterns into the pipeline
would guarantee the two copies drift apart and the score reported here would
stop describing the thing actually being served. So this module imports the
app's implementation and only measures it.

What the baseline is for: it establishes the floor. A BiLSTM that cannot
beat a page of regexes is not learning anything, and knowing that number is
what makes "BERT scores 0.76" meaningful rather than merely large.

Run it:

    python -m pipeline.models.ner.baseline_rules --limit 2000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from pipeline import config

OUT_DIR = config.OUTPUT_DIR / "models" / "ner" / "rules"
SILVER_PATH = config.OUTPUT_DIR / "ner_silver" / "silver_bio.jsonl"


def _load_rule_module():
    """Import the app's rule engine.

    The app directory is prepended to sys.path rather than made a package
    dependency: the app must stay installable on EC2 without the pipeline,
    so the coupling is allowed to run in this direction only.
    """
    app_src = config.APP_DIR
    if str(app_src) not in sys.path:
        sys.path.insert(0, str(app_src))
    from src import rules_ner                      # noqa: WPS433

    return rules_ner


def _load_silver(limit: int | None):
    if not SILVER_PATH.exists():
        raise FileNotFoundError(
            f"{SILVER_PATH} not found. Generate it first:\n"
            f"  python -m pipeline.data.silver_labels"
        )
    records = []
    with SILVER_PATH.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            records.append(json.loads(line))
    return records


def _spans_from_tags(tokens, tags) -> set[tuple[int, int, str]]:
    """Gold spans as (start_token, end_token, label) triples."""
    from pipeline.data.bio_tags import bio_to_spans

    return {
        (start, end, label)
        for _, label, start, end in bio_to_spans(tokens, tags)
    }


RULE_LABELS = (
    "PERSON", "ORG", "GPE", "DATE", "TIME", "MONEY", "PERCENT",
    "CARDINAL", "ORDINAL", "QUANTITY", "NORP",
)


def _spans_from_rules(rules_ner, tokens) -> set[tuple[int, int, str]]:
    """Run the rule engine and convert its output to token spans.

    The rules work on raw text, so the tokens are rejoined with single
    spaces and offsets recomputed. The app's own ``to_bio`` then does the
    span-to-tag conversion, and the same ``bio_to_spans`` used on the gold
    side turns it back -- so both sides of the comparison pass through
    identical code and no difference can come from the conversion itself.
    """
    text = " ".join(tokens)

    offsets, position = [], 0
    for token in tokens:
        offsets.append((position, position + len(token)))
        position += len(token) + 1

    spans = rules_ner.extract(text)
    tags = rules_ner.to_bio(tokens, spans, offsets)
    return _spans_from_tags(tokens, tags)


def evaluate(limit: int | None = None) -> dict:
    """Micro and per-type precision / recall / F1 against the silver labels.

    Exact-span matching: a prediction counts only when both boundaries and
    the label agree. Partial credit for overlapping spans would flatter the
    rules, which frequently capture one word too many.
    """
    rules_ner = _load_rule_module()
    records = _load_silver(limit)
    print(f"Scoring the rule baseline on {len(records):,} articles")

    counts: dict[str, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0}
    )

    for record in records:
        tokens = record["tokens"]
        gold = _spans_from_tags(tokens, record["tags"])
        predicted = _spans_from_rules(rules_ner, tokens)

        # The rule engine emits 11 of the 18 silver types. Scoring it
        # against all 18 would charge it with missing seven types it never
        # claims to find, so recall is measured on its own label set.
        gold = {span for span in gold if span[2] in RULE_LABELS}

        for span in predicted & gold:
            counts[span[2]]["tp"] += 1
        for span in predicted - gold:
            counts[span[2]]["fp"] += 1
        for span in gold - predicted:
            counts[span[2]]["fn"] += 1

    per_type, totals = {}, {"tp": 0, "fp": 0, "fn": 0}
    for label, c in sorted(counts.items()):
        per_type[label] = _prf(c)
        for key in totals:
            totals[key] += c[key]

    report = {
        "note": (
            "Scored against spaCy silver labels with exact span matching. "
            "Restricted to the entity types the rule engine emits."
        ),
        "articles": len(records),
        "micro": _prf(totals),
        "per_type": per_type,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(report, indent=4), encoding="utf-8"
    )
    print(json.dumps(report["micro"], indent=2))
    print(f"Artifacts -> {OUT_DIR}")
    return report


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=2000,
                        help="articles to score (None for all)")
    args = parser.parse_args(argv)
    evaluate(args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
