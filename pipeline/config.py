"""Single source of truth for paths, splits and hyperparameters.

Every number in this file is the value that was actually used to produce the
artifacts in ``news-intelligence-app/artifacts/``. Where a value could be read
back out of a saved config or checkpoint, the comment says which file it came
from, so any claim made in the report can be traced to a file on disk.

Nothing here is read at app runtime. The app has its own ``src/catalog.py``.
"""

from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
# PROJECT_ROOT is the repository root: the folder holding both the pipeline
# and the deployable app. Everything else is derived from it so the project
# can be cloned anywhere (including onto an EC2 box) without edits.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

APP_DIR = PROJECT_ROOT / "news-intelligence-app"
ARTIFACT_DIR = APP_DIR / "artifacts"

# Training writes here; the app reads from ARTIFACT_DIR. Keeping the two
# separate means a half-finished training run can never corrupt a model the
# app is currently serving -- you copy across only once the run succeeded.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
EDA_DIR = OUTPUT_DIR / "eda"
REPORT_DIR = OUTPUT_DIR / "reports"
SPLIT_DIR = OUTPUT_DIR / "splits"

# The raw PENS export. Override with NEWS_DATASET_CSV when the file sits
# elsewhere (on Colab it lives under /content/drive/MyDrive/...).
RAW_CSV = Path(
    os.getenv("NEWS_DATASET_CSV", PROJECT_ROOT / "news_dataset-006.csv")
)

# --------------------------------------------------------------------------
# Dataset schema
# --------------------------------------------------------------------------
# Column names exactly as they appear in the PENS CSV header. They are listed
# here rather than hard-coded at each call site so a renamed column is a
# one-line fix.
COL_ID = "News ID"
COL_CATEGORY = "Category"
COL_TOPIC = "Topic"
COL_HEADLINE = "Headline"
COL_BODY = "News body"
COL_TITLE_ENTITY = "Title entity"
COL_ENTITY_CONTENT = "Entity content"

# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
# 80/10/10, stratified on Category so every split keeps the same class mix,
# and disjoint by News ID so no article can leak from train into test.
RANDOM_SEED = 42
TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10

# Articles shorter than this after cleaning are dropped: a 30-character body
# carries no signal for classification and produces a degenerate summary pair.
#
# This threshold is the reason the pipeline reports 97,223 usable articles
# where the original project reported 113,704. The raw file holds 113,762
# rows; at MIN_BODY_CHARS = 200 the filters remove 14,437 very short bodies,
# 2,096 duplicate bodies and 6 empty headlines. The original run kept the
# short articles. Lower this to 50 to reproduce its row count -- the extra
# articles are mostly photo captions and one-line wire stubs, which is why
# the stricter default is kept here. Either way the exact breakdown is
# written to outputs/reports/data_preparation.json rather than asserted.
MIN_BODY_CHARS = 200
MIN_HEADLINE_CHARS = 10

# --------------------------------------------------------------------------
# Feature representations (spec section 2: BoW vs TF-IDF vs Word2Vec)
# --------------------------------------------------------------------------
BOW_MAX_FEATURES = 50_000
BOW_NGRAM_RANGE = (1, 1)
BOW_MIN_DF = 3

TFIDF_MAX_FEATURES = 50_000
TFIDF_NGRAM_RANGE = (1, 2)   # bigrams help with phrases such as "stock market"
TFIDF_MIN_DF = 3
TFIDF_SUBLINEAR_TF = True    # damps the effect of very long articles

WORD2VEC_DIM = 200
WORD2VEC_WINDOW = 5
WORD2VEC_MIN_COUNT = 5
WORD2VEC_EPOCHS = 5
WORD2VEC_SG = 1              # 1 = skip-gram; better on a mid-sized corpus
WORD2VEC_WORKERS = 4

# --------------------------------------------------------------------------
# Classification
# --------------------------------------------------------------------------
# Recovered from artifacts/classification/bilstm/best_model.pt (tensor shapes)
# and .../bilstm/label_map.json (16 classes).
BILSTM_CLS = {
    "vocab_size": 223_470,
    "embedding_dim": 128,
    "hidden_dim": 128,
    "num_layers": 2,
    "bidirectional": True,
    "fc_hidden": 128,
    "num_classes": 16,
    "dropout": 0.3,
    "max_len": 300,
    "batch_size": 64,
    "epochs": 5,
    "learning_rate": 1e-3,
    "min_freq": 2,
}

# Recovered from artifacts/classification/distilbert/train_config.json.
DISTILBERT_CLS = {
    "model_checkpoint": "distilbert-base-uncased",
    "max_length": 256,
    "epochs": 2,
    "per_device_batch_size": 16,
    "learning_rate": 3e-5,
    "fp16": True,
    "num_classes": 15,
}

# --------------------------------------------------------------------------
# NER
# --------------------------------------------------------------------------
# Gold labels do not exist for PENS, so spaCy's en_core_web_sm NER supplies
# "silver" annotations. Every NER score in this project is therefore agreement
# with spaCy, not agreement with a human -- stated plainly in the report.
SPACY_MODEL = "en_core_web_sm"
NER_ENTITY_TYPES = (
    "CARDINAL", "DATE", "EVENT", "FAC", "GPE", "LANGUAGE", "LAW", "LOC",
    "MONEY", "NORP", "ORDINAL", "ORG", "PERCENT", "PERSON", "PRODUCT",
    "QUANTITY", "TIME", "WORK_OF_ART",
)
NER_TAGGING_SCHEME = "BIO"

# Recovered from artifacts/ner/bilstm/config.json.
BILSTM_NER = {
    "vocab_size": 216_680,
    "num_tags": 36,          # 18 types x B/I, plus O and <pad>
    "embedding_dim": 128,
    "hidden_dim": 128,
    "max_len": 128,
    "pad_word_id": 0,
    "unk_word_id": 1,
    "pad_tag_id": 1,
    "normalize_digits": True,
    "use_crf": False,        # linear decoder; CRF is available behind a flag
    "batch_size": 64,
    "epochs": 3,
    "learning_rate": 1e-3,
}

# Recovered from artifacts/ner/bert/alignment_config.json.
BERT_NER = {
    "model_checkpoint": "bert-base-cased",
    "max_length": 128,
    "align_method": "first_subword_piece",
    "ignore_index": -100,
    "epochs": 2,
    "per_device_batch_size": 32,
    "learning_rate": 5e-5,
    "num_labels": 35,
}

# --------------------------------------------------------------------------
# Summarization (body -> headline)
# --------------------------------------------------------------------------
# Recovered from artifacts/summarization/extractive/config.json.
EXTRACTIVE = {
    "top_k_sentences": 2,
    "max_words": 75,
    "sentence_segmenter": "spacy_sentencizer",
}

# Recovered from artifacts/summarization/seq2seq/config.json.
SEQ2SEQ = {
    "emb_dim": 128,
    "hidden_dim": 128,
    "max_src_len": 200,
    "max_tgt_len": 45,
    "src_vocab_size": 40_000,
    "tgt_vocab_size": 10_465,
    "pad_token": 0,
    "unk_token": 1,
    "bos_token": 2,
    "eos_token": 3,
    "batch_size": 64,
    "epochs": 5,
    "learning_rate": 1e-3,
    "teacher_forcing_ratio": 0.5,
}

# Recovered from artifacts/summarization/t5/checkpoints/*/config.json
# (d_model 512 / 6 layers / 8 heads identifies the checkpoint as t5-small).
T5_SUM = {
    "model_checkpoint": "t5-small",
    "source_prefix": "summarize: ",
    "max_source_length": 512,
    "max_target_length": 32,
    "epochs": 2,
    "per_device_batch_size": 8,
    "learning_rate": 1e-4,
}


def ensure_output_dirs() -> None:
    """Create the output folders. Safe to call repeatedly."""
    for directory in (OUTPUT_DIR, EDA_DIR, REPORT_DIR, SPLIT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
