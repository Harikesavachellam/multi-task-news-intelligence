"""Fine-tune BERT for token classification (spec section 4.2 [3]).

Settings come from ``config.BERT_NER``, read out of
``artifacts/ner/bert/alignment_config.json``: bert-base-cased, max length
128, first-subword alignment, ignore index -100.

Two decisions in this file matter more than the hyperparameters.

**bert-base-cased, not uncased.** Casing is the single strongest signal a
NER model has. "Apple" is a company and "apple" is fruit; "May" is a month
and "may" is a verb. An uncased model throws that away before the first
layer and is measurably worse at this task, which is why the classification
model in this project is uncased and this one is not.

**First-subword alignment.** BERT splits "Volkswagen" into several
wordpieces, but the label belongs to the word. Only the first piece carries
the label; the rest are set to -100, which PyTorch's cross-entropy ignores.
Labelling every piece would weight long entity names more heavily than
short ones purely because of how the tokenizer happened to split them.

Run it:

    python -m pipeline.models.ner.train_bert --limit 20000
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from pipeline import config
from pipeline.data.bio_tags import align_labels_to_subwords, build_tag_vocabulary

OUT_DIR = config.OUTPUT_DIR / "models" / "ner" / "bert"
SILVER_PATH = config.OUTPUT_DIR / "ner_silver" / "silver_bio.jsonl"

_HF_HINT = (
    "This script needs transformers, datasets, torch and seqeval:\n"
    "  pip install torch transformers datasets accelerate seqeval"
)


def _require_hf():
    try:
        import torch                                           # noqa: F401
        from datasets import Dataset
        from transformers import (
            AutoModelForTokenClassification,
            AutoTokenizer,
            DataCollatorForTokenClassification,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_HF_HINT) from exc
    return (Dataset, AutoModelForTokenClassification, AutoTokenizer,
            DataCollatorForTokenClassification, Trainer, TrainingArguments)


def load_silver(limit: int | None):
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


def make_metric_fn(id2label: dict[int, str]):
    """Entity-level P/R/F1 via seqeval, falling back to token accuracy.

    seqeval is the right metric because it scores *entities*, not tokens.
    Getting two of the three tokens in "New York City" right is not two
    thirds of a correct entity -- it is one wrong entity, and token
    accuracy would hide that. Token accuracy also looks deceptively high on
    this task simply because around 85% of tokens are tagged O.
    """
    try:
        from seqeval.metrics import (
            classification_report,
            f1_score,
            precision_score,
            recall_score,
        )
    except ImportError:                              # pragma: no cover
        def fallback(eval_prediction):
            logits, labels = eval_prediction
            predictions = np.argmax(logits, axis=-1)
            keep = labels != config.BERT_NER["ignore_index"]
            return {
                "token_accuracy": float(
                    (predictions[keep] == labels[keep]).mean()
                ),
                "note": "install seqeval for entity-level F1",
            }
        return fallback

    def compute(eval_prediction):
        logits, labels = eval_prediction
        predictions = np.argmax(logits, axis=-1)

        true_tags, predicted_tags = [], []
        for prediction_row, label_row in zip(predictions, labels):
            keep = label_row != config.BERT_NER["ignore_index"]
            true_tags.append([id2label[int(i)] for i in label_row[keep]])
            predicted_tags.append(
                [id2label[int(i)] for i in prediction_row[keep]]
            )

        return {
            "precision": precision_score(true_tags, predicted_tags),
            "recall": recall_score(true_tags, predicted_tags),
            "f1": f1_score(true_tags, predicted_tags),
            "report": classification_report(
                true_tags, predicted_tags, output_dict=True, zero_division=0
            ),
        }

    return compute


def train(records, epochs: int) -> dict:
    (Dataset, AutoModelForTokenClassification, AutoTokenizer,
     DataCollatorForTokenClassification, Trainer, TrainingArguments) = _require_hf()
    import torch

    settings = config.BERT_NER
    label2id = build_tag_vocabulary(include_pad=False)
    id2label = {index: tag for tag, index in label2id.items()}
    print(f"{len(records):,} articles | {len(label2id)} tags")

    tokenizer = AutoTokenizer.from_pretrained(settings["model_checkpoint"])

    def encode(batch):
        encoded = tokenizer(
            batch["tokens"],
            # The input is already split into words, so the tokenizer must
            # be told not to re-split on whitespace -- otherwise word_ids()
            # no longer lines up with our tag list.
            is_split_into_words=True,
            truncation=True,
            max_length=settings["max_length"],
        )

        all_labels = []
        for row, tags in enumerate(batch["tags"]):
            word_labels = [label2id.get(tag, label2id["O"]) for tag in tags]
            all_labels.append(
                align_labels_to_subwords(
                    word_labels,
                    encoded.word_ids(batch_index=row),
                    ignore_index=settings["ignore_index"],
                )
            )
        encoded["labels"] = all_labels
        return encoded

    split = int(len(records) * 0.9)
    def to_dataset(subset):
        return Dataset.from_dict({
            "tokens": [r["tokens"] for r in subset],
            "tags": [r["tags"] for r in subset],
        }).map(encode, batched=True, remove_columns=["tokens", "tags"])

    train_dataset = to_dataset(records[:split])
    val_dataset = to_dataset(records[split:])

    model = AutoModelForTokenClassification.from_pretrained(
        settings["model_checkpoint"],
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id,
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arguments = TrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=settings["per_device_batch_size"],
        per_device_eval_batch_size=settings["per_device_batch_size"] * 2,
        learning_rate=settings["learning_rate"],
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=2,
        seed=config.RANDOM_SEED,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=make_metric_fn(id2label),
    )

    trainer.train()
    metrics = trainer.evaluate()

    final = OUT_DIR / "final_model"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))

    (OUT_DIR / "label_map.json").write_text(
        json.dumps(label2id, indent=4), encoding="utf-8"
    )
    (OUT_DIR / "alignment_config.json").write_text(
        json.dumps({
            "model_checkpoint": settings["model_checkpoint"],
            "max_length": settings["max_length"],
            "align_method": settings["align_method"],
            "ignore_index": settings["ignore_index"],
        }, indent=4),
        encoding="utf-8",
    )
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=4, default=float), encoding="utf-8"
    )

    if not any((final / n).exists()
               for n in ("model.safetensors", "pytorch_model.bin")):
        print(f"WARNING: no weight file written to {final}")

    print(f"Artifacts -> {OUT_DIR}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20_000)
    parser.add_argument("--epochs", type=int,
                        default=config.BERT_NER["epochs"])
    args = parser.parse_args(argv)

    train(load_silver(args.limit), args.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
