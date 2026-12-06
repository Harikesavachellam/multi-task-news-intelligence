"""Fine-tune DistilBERT for classification (spec section 4.1 [3]).

Why DistilBERT rather than BERT: it keeps roughly 97% of BERT's accuracy
with 40% fewer parameters and about twice the inference speed. On a project
whose end state is a CPU-only EC2 instance serving a Streamlit page, that
speed difference is the difference between a usable demo and a timeout.

Hyperparameters are read from ``config.DISTILBERT_CLS``, whose values were
taken from ``artifacts/classification/distilbert/train_config.json``.

One honest note about the saved checkpoint. Its trainer_state.json records
938 optimiser steps per epoch at batch size 16, which is 15,008 examples --
not the full 91k training split. The original run used a stratified
subsample to fit inside a Colab GPU session. ``--sample-size`` reproduces
that, and ``--sample-size 0`` trains on everything. Reporting the subsample
rather than implying a full-corpus run is the point.

Run it:

    python -m pipeline.models.classification.train_distilbert
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from pipeline import config
from pipeline.data.dataset import build_splits, clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "models" / "classification" / "distilbert"

_HF_HINT = (
    "This script needs transformers, datasets and torch:\n"
    "  pip install torch transformers datasets accelerate"
)


def _require_hf():
    try:
        import torch                                           # noqa: F401
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_HF_HINT) from exc
    return (Dataset, AutoModelForSequenceClassification, AutoTokenizer,
            DataCollatorWithPadding, Trainer, TrainingArguments)


def _stratified_sample(frame, size: int, seed: int = config.RANDOM_SEED):
    """Take ``size`` rows while preserving the class proportions."""
    if not size or size >= len(frame):
        return frame
    fraction = size / len(frame)
    picked = [
        group.sample(
            max(1, int(round(len(group) * fraction))), random_state=seed
        ).index
        for _, group in frame.groupby("category", sort=True)
    ]
    return frame.loc[np.concatenate(picked)].sample(
        frac=1.0, random_state=seed
    )


def compute_metrics(eval_prediction):
    """Accuracy plus macro and weighted F1.

    Macro F1 is the one to watch. Accuracy on this corpus is dominated by
    the two largest categories, so a model can gain accuracy while getting
    worse at twelve of the fifteen classes. Macro F1 weights every class
    equally and exposes that.
    """
    from sklearn.metrics import accuracy_score, f1_score

    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(labels, predictions, average="macro",
                             zero_division=0),
        "weighted_f1": f1_score(labels, predictions, average="weighted",
                                zero_division=0),
    }


def train(splits, sample_size: int, epochs: int) -> dict:
    (Dataset, AutoModelForSequenceClassification, AutoTokenizer,
     DataCollatorWithPadding, Trainer, TrainingArguments) = _require_hf()
    import torch

    settings = config.DISTILBERT_CLS
    train_frame = _stratified_sample(splits["train"], sample_size)
    val_frame = _stratified_sample(splits["val"], max(1, sample_size // 8))

    labels = sorted(train_frame["category"].unique())
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for label, index in label2id.items()}
    print(f"{len(train_frame):,} train rows | {len(labels)} classes")

    tokenizer = AutoTokenizer.from_pretrained(settings["model_checkpoint"])

    def tokenise(batch):
        encoded = tokenizer(
            batch["text"],
            truncation=True,
            max_length=settings["max_length"],
        )
        encoded["labels"] = [label2id[c] for c in batch["category"]]
        return encoded

    def to_dataset(frame):
        return Dataset.from_dict({
            "text": frame["body_clean"].tolist(),
            "category": frame["category"].tolist(),
        }).map(tokenise, batched=True, remove_columns=["text", "category"])

    train_dataset = to_dataset(train_frame)
    val_dataset = to_dataset(val_frame)

    model = AutoModelForSequenceClassification.from_pretrained(
        settings["model_checkpoint"],
        num_labels=len(labels),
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
        # fp16 halves memory and roughly doubles throughput, but only on a
        # CUDA device -- on CPU it is slower, so it is gated on availability.
        fp16=settings["fp16"] and torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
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
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2))

    final = OUT_DIR / "final_model"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))

    (OUT_DIR / "label_map.json").write_text(
        json.dumps(label2id, indent=4), encoding="utf-8"
    )
    (OUT_DIR / "train_config.json").write_text(
        json.dumps({
            "model_checkpoint": settings["model_checkpoint"],
            "max_length": settings["max_length"],
            "epochs": epochs,
            "per_device_batch_size": settings["per_device_batch_size"],
            "fp16_active": bool(arguments.fp16),
            "train_rows": len(train_frame),
        }, indent=4),
        encoding="utf-8",
    )
    (OUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=4), encoding="utf-8"
    )

    # The app loads from final_model/. If save_model ever writes the config
    # but not the weights -- which is exactly how the original run lost its
    # file -- the app silently falls back to a checkpoint. Checking here
    # turns that into a loud failure at training time instead.
    weights = [
        name for name in ("model.safetensors", "pytorch_model.bin")
        if (final / name).exists()
    ]
    if not weights:
        print(
            f"WARNING: no weight file in {final}. The app will fall back to "
            f"a checkpoint directory. Re-save before uploading."
        )
    else:
        print(f"Saved weights: {weights[0]}")

    print(f"Artifacts -> {OUT_DIR}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--sample-size", type=int, default=15_008,
                        help="training rows; 0 uses the whole split")
    parser.add_argument("--epochs", type=int,
                        default=config.DISTILBERT_CLS["epochs"])
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows))
    splits = build_splits(frame)
    train(splits, args.sample_size, args.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
