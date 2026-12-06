"""Fine-tune T5 for headline generation (spec section 4.3 [3]).

Settings come from ``config.T5_SUM``, identified from
``artifacts/summarization/t5/checkpoints/*/config.json`` -- d_model 512,
6 layers, 8 heads, which is t5-small.

Why T5 beats both baselines here (ROUGE-1 0.33 against 0.17 extractive and
0.08 for the from-scratch seq2seq) comes down to two things the others
cannot have. It arrives already knowing English from a far larger corpus
than PENS, so it spends its fine-tuning budget learning the *task* rather
than the language. And it is genuinely abstractive: it can emit a word that
never appears in the article, which an extractive model is incapable of and
the small GRU is too under-trained to do well.

The ``summarize: `` prefix is not decoration. T5 was pretrained with every
task expressed as text-to-text and distinguished by exactly such a prefix,
so using the one it already knows puts the fine-tuning closer to its
pretraining distribution.

A note on ``max_target_length=32``: these targets are headlines, not
paragraphs. Leaving the default of 128 would pad every batch to four times
the needed width and waste most of the compute on padding.

Run it:

    python -m pipeline.models.summarization.train_t5 --nrows 20000
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from pipeline import config
from pipeline.data.dataset import build_splits, clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "models" / "summarization" / "t5"

_HF_HINT = (
    "This script needs transformers, datasets, torch and sentencepiece:\n"
    "  pip install torch transformers datasets accelerate sentencepiece"
)


def _require_hf():
    try:
        import torch                                           # noqa: F401
        from datasets import Dataset
        from transformers import (
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
            DataCollatorForSeq2Seq,
            Seq2SeqTrainer,
            Seq2SeqTrainingArguments,
        )
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_HF_HINT) from exc
    return (Dataset, AutoModelForSeq2SeqLM, AutoTokenizer,
            DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments)


def make_metric_fn(tokenizer):
    """ROUGE over decoded text.

    Uses the same ROUGE implementation as the extractive baseline, so the
    three summarization numbers in the comparison table are produced by one
    function and are genuinely comparable. Scoring one model with
    ``rouge_score`` and another with a hand-rolled metric is a common way to
    produce a table that cannot be trusted.
    """
    from pipeline.models.summarization.baseline_extractive import rouge_scores

    def compute(eval_prediction):
        predictions, labels = eval_prediction
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        predictions = np.argmax(predictions, axis=-1) \
            if predictions.ndim == 3 else predictions

        decoded_predictions = tokenizer.batch_decode(
            predictions, skip_special_tokens=True
        )
        # -100 marks padding in the labels and is not a valid token id, so
        # it has to be swapped back to the pad id before decoding.
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(
            labels, skip_special_tokens=True
        )

        totals = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
        for prediction, reference in zip(decoded_predictions, decoded_labels):
            scores = rouge_scores(prediction, reference)
            for key in totals:
                totals[key] += scores[key]

        n = max(1, len(decoded_predictions))
        return {key: value / n for key, value in totals.items()}

    return compute


def train(splits, epochs: int, sample_size: int) -> dict:
    (Dataset, AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
     Seq2SeqTrainer, Seq2SeqTrainingArguments) = _require_hf()
    import torch

    settings = config.T5_SUM
    train_frame = splits["train"]
    val_frame = splits["val"]
    if sample_size and sample_size < len(train_frame):
        train_frame = train_frame.sample(
            sample_size, random_state=config.RANDOM_SEED
        )
        val_frame = val_frame.sample(
            min(len(val_frame), max(1, sample_size // 8)),
            random_state=config.RANDOM_SEED,
        )
    print(f"{len(train_frame):,} train pairs")

    tokenizer = AutoTokenizer.from_pretrained(settings["model_checkpoint"])

    def encode(batch):
        model_inputs = tokenizer(
            [settings["source_prefix"] + t for t in batch["body"]],
            max_length=settings["max_source_length"],
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["headline"],
            max_length=settings["max_target_length"],
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def to_dataset(frame):
        return Dataset.from_dict({
            "body": frame["body_clean"].tolist(),
            "headline": frame["headline_clean"].tolist(),
        }).map(encode, batched=True, remove_columns=["body", "headline"])

    train_dataset = to_dataset(train_frame)
    val_dataset = to_dataset(val_frame)

    model = AutoModelForSeq2SeqLM.from_pretrained(
        settings["model_checkpoint"]
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    arguments = Seq2SeqTrainingArguments(
        output_dir=str(OUT_DIR / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=settings["per_device_batch_size"],
        per_device_eval_batch_size=settings["per_device_batch_size"] * 2,
        learning_rate=settings["learning_rate"],
        # T5 is numerically unstable in fp16 -- it was pretrained in bf16
        # and overflows readily. This is a well-known failure that shows up
        # as a loss of NaN after a few hundred steps.
        fp16=False,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        predict_with_generate=True,
        generation_max_length=settings["max_target_length"],
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rouge1",
        greater_is_better=True,
        logging_steps=100,
        save_total_limit=2,
        seed=config.RANDOM_SEED,
        report_to=[],
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
        compute_metrics=make_metric_fn(tokenizer),
    )

    trainer.train()
    metrics = trainer.evaluate()
    print(json.dumps(metrics, indent=2, default=float))

    final = OUT_DIR / "final_model"
    trainer.save_model(str(final))
    tokenizer.save_pretrained(str(final))

    (OUT_DIR / "metrics.json").write_text(
        json.dumps({
            "mean_rouge1": metrics.get("eval_rouge1"),
            "mean_rouge2": metrics.get("eval_rouge2"),
            "mean_rougeL": metrics.get("eval_rougeL"),
        }, indent=4, default=float),
        encoding="utf-8",
    )
    (OUT_DIR / "train_config.json").write_text(
        json.dumps({**settings, "epochs": epochs,
                    "train_rows": len(train_frame)}, indent=4),
        encoding="utf-8",
    )

    if not any((final / n).exists()
               for n in ("model.safetensors", "pytorch_model.bin")):
        print(f"WARNING: no weight file written to {final}")

    print(f"Artifacts -> {OUT_DIR}")
    return metrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=config.T5_SUM["epochs"])
    parser.add_argument("--sample-size", type=int, default=6000,
                        help="training pairs; 0 uses the whole split")
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows))
    train(build_splits(frame), args.epochs, args.sample_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
