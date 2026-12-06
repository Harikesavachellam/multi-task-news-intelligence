"""Declarative catalogue of every model the application can serve.

Three tasks x three model families, exactly as the project specification requires:

    [1] Traditional ML / classical baseline
    [2] Custom deep learning built from scratch
    [3] Fine-tuned pretrained transformer

Each entry carries the artifact paths it needs. ``registry.availability`` checks
those paths at runtime, so the UI only ever offers models whose weights are
actually present -- the app degrades gracefully instead of crashing on a missing
file. Paths are relative to ``ARTIFACT_ROOT`` (see ``paths.py``).

``dirs`` lists candidate Hugging Face directories in priority order. This matters
for DistilBERT: ``final_model`` holds the config and tokenizer but its
``model.safetensors`` never finished uploading to Drive, while
``checkpoints/checkpoint-938`` is a complete, loadable folder. The first
directory that actually contains weights wins.
"""

from __future__ import annotations

CLASSIFICATION = "classification"
NER = "ner"
SUMMARIZATION = "summarization"

TASKS = (CLASSIFICATION, NER, SUMMARIZATION)

TASK_LABELS = {
    CLASSIFICATION: "Classification",
    NER: "Named Entity Recognition",
    SUMMARIZATION: "Summarization",
}

FAMILY_ML = "From-Scratch ML"
FAMILY_DL = "From-Scratch DL"
FAMILY_TRANSFORMER = "Pretrained Transformer"

FAMILIES = (FAMILY_ML, FAMILY_DL, FAMILY_TRANSFORMER)

FAMILY_BLURB = {
    FAMILY_ML: "Classical baseline -- sparse features, no neural network.",
    FAMILY_DL: "Custom architecture trained from scratch on this corpus.",
    FAMILY_TRANSFORMER: "Pretrained transformer fine-tuned on this corpus.",
}


CATALOG: dict[str, dict[str, list[dict]]] = {
    CLASSIFICATION: {
        FAMILY_ML: [
            {
                "key": "tfidf_logreg",
                "name": "TF-IDF + Logistic Regression",
                "type": "sklearn",
                "features": "TF-IDF",
                "files": {
                    "pipeline": "classification/ml/TFIDF_LogisticRegression_pipeline.joblib"
                },
                "label_map": "classification/ml/label_map.json",
                "metrics": "classification/ml/metrics.json",
                "metrics_key": "TFIDF_LogisticRegression",
                "notes": "Best classical pipeline on the validation split (accuracy 0.785).",
            },
            {
                "key": "bow_logreg",
                "name": "Bag-of-Words + Logistic Regression",
                "type": "sklearn",
                "features": "Bag of Words",
                "files": {
                    "pipeline": "classification/ml/BoW_LogisticRegression_pipeline.joblib"
                },
                "label_map": "classification/ml/label_map.json",
                "metrics": "classification/ml/metrics.json",
                "metrics_key": "BoW_LogisticRegression",
                "notes": "Same classifier as above on raw counts -- the BoW vs TF-IDF comparison.",
            },
            {
                "key": "bow_nb",
                "name": "Bag-of-Words + Multinomial Naive Bayes",
                "type": "sklearn",
                "features": "Bag of Words",
                "files": {"pipeline": "classification/ml/BoW_NaiveBayes_pipeline.joblib"},
                "label_map": "classification/ml/label_map.json",
                "metrics": "classification/ml/metrics.json",
                "metrics_key": "BoW_NaiveBayes",
                "notes": "Generative baseline; fastest of the three.",
            },
        ],
        FAMILY_DL: [
            {
                "key": "bilstm",
                "name": "BiLSTM classifier (2 layers, learned embeddings)",
                "type": "bilstm_cls",
                "features": "Learned 128-d embeddings",
                "files": {
                    "weights": "classification/bilstm/best_model.pt",
                    "vocab": "classification/bilstm/vocab.json",
                },
                "label_map": "classification/bilstm/label_map.json",
                "notes": (
                    "Architecture recovered from the checkpoint tensor shapes: "
                    "Embedding(223470, 128) -> 2-layer BiLSTM(128) -> "
                    "Dropout -> Linear(256, 128) -> ReLU -> Linear(128, 16)."
                ),
            }
        ],
        FAMILY_TRANSFORMER: [
            {
                "key": "distilbert",
                "name": "DistilBERT (fine-tuned)",
                "type": "hf_seqcls",
                "features": "WordPiece subwords, 256 tokens",
                "dirs": [
                    "classification/distilbert/final_model",
                    "classification/distilbert/checkpoints/checkpoint-938",
                    "classification/distilbert/checkpoints/checkpoint-1876",
                ],
                "label_map": "classification/distilbert/label_map.json",
                "metrics": "classification/distilbert/metrics.json",
                "notes": (
                    "Trained 2 epochs at max_length 256. Scored 0.766 accuracy -- "
                    "below TF-IDF + Logistic Regression, which suggests it is "
                    "under-trained rather than unsuitable."
                ),
            }
        ],
    },
    NER: {
        FAMILY_ML: [
            {
                "key": "rules",
                "name": "Rule-based baseline (regex + gazetteer)",
                "type": "rule_based",
                "features": "Hand-written patterns",
                "files": {},
                "notes": (
                    "The weak baseline the specification asks for. Needs no weights, "
                    "so it is always available."
                ),
            }
        ],
        FAMILY_DL: [
            {
                "key": "bilstm_ner",
                "name": "BiLSTM token tagger",
                "type": "bilstm_ner",
                "features": "Learned 128-d embeddings",
                "files": {
                    "weights": "ner/bilstm/best_model.pt",
                    "vocab": "ner/bilstm/vocab.json",
                    "config": "ner/bilstm/config.json",
                },
                "label_map": "ner/bilstm/label_map.json",
                "metrics": "ner/bilstm/metrics.json",
                "notes": (
                    "Scored micro-F1 0.834 when trained, but the checkpoint never "
                    "finished uploading to Drive. Retrain to enable."
                ),
            }
        ],
        FAMILY_TRANSFORMER: [
            {
                "key": "bert_ner",
                "name": "BERT-base-cased token classifier",
                "type": "hf_tokcls",
                "features": "WordPiece subwords, 128 tokens",
                "dirs": [
                    "ner/bert/final_model",
                    "ner/bert/checkpoints/checkpoint-626",
                    "ner/bert/checkpoints/checkpoint-313",
                ],
                "label_map": "ner/bert/label_map.json",
                "metrics": "ner/bert/metrics.json",
                "notes": (
                    "Scored micro-F1 0.778. Weights are absent from every checkpoint "
                    "folder; retrain to enable."
                ),
            }
        ],
    },
    SUMMARIZATION: {
        FAMILY_ML: [
            {
                "key": "extractive",
                "name": "Extractive TF-IDF sentence ranker",
                "type": "extractive",
                "features": "TF-IDF sentence scores",
                "files": {},
                "config": "summarization/extractive/config.json",
                "metrics": "summarization/extractive/metrics.json",
                "notes": (
                    "Ranks sentences by summed TF-IDF weight and keeps the top k. "
                    "Pure code, always available."
                ),
            }
        ],
        FAMILY_DL: [
            {
                "key": "seq2seq",
                "name": "GRU encoder-decoder with attention",
                "type": "seq2seq_attention",
                "features": "Learned 128-d embeddings",
                "files": {
                    "weights": "summarization/seq2seq/best_model.pt",
                    "config": "summarization/seq2seq/config.json",
                    "src_vocab": "summarization/seq2seq/src_vocab.json",
                    "tgt_vocab": "summarization/seq2seq/tgt_vocab.json",
                },
                "metrics": "summarization/seq2seq/metrics.json",
                "notes": (
                    "Bahdanau-style attention over a bidirectional GRU encoder. "
                    "Checkpoint was never saved; retrain to enable."
                ),
            }
        ],
        FAMILY_TRANSFORMER: [
            {
                "key": "t5",
                "name": "T5 (fine-tuned)",
                "type": "hf_seq2seq",
                "features": "SentencePiece subwords",
                "dirs": [
                    "summarization/t5/final_model",
                    "summarization/t5/checkpoints/checkpoint-2250",
                    "summarization/t5/checkpoints/checkpoint-1500",
                    "summarization/t5/checkpoints/checkpoint-750",
                ],
                "prefix": "summarize: ",
                "notes": (
                    "Reached ROUGE-1 0.365 after one epoch of three. Training was "
                    "interrupted and no weights survive; retrain to enable."
                ),
            }
        ],
    },
}


def spec(task: str, family: str, key: str) -> dict:
    """Look up one catalogue entry."""
    for entry in CATALOG[task][family]:
        if entry["key"] == key:
            return entry
    raise KeyError(f"No model '{key}' for {task}/{family}")


def iter_specs():
    """Yield (task, family, entry) for every model in the catalogue."""
    for task, families in CATALOG.items():
        for family, entries in families.items():
            for entry in entries:
                yield task, family, entry
