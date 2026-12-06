# Multi-Task News Intelligence System

Classification, NER and summarization over the Microsoft PENS news corpus,
with a from-scratch baseline, a custom deep model and a fine-tuned
transformer for each task, served through one Streamlit application and
deployable to AWS.

```
.
├── pipeline/                 data prep, EDA, training, evaluation
├── news-intelligence-app/    the Streamlit application (what gets deployed)
├── deployment/               EC2, S3, RDS
├── outputs/                  generated: figures, reports, splits, models
└── news_dataset-006.csv      the PENS export
```

The split between `pipeline/` and `news-intelligence-app/` is the main
structural decision. Research code and serving code have different
dependencies and different lifetimes: the app has to run on a CPU-only EC2
instance without gensim, spaCy or the 500 MB dataset. So the dependency
runs one way — the pipeline writes artifacts, the app reads them, and the
app never imports from the pipeline.

## Quick start

```bash
pip install -r news-intelligence-app/requirements.txt

# the two things that run immediately, with no training and no GPU
python -m pipeline.eda.run_eda --nrows 20000
python -m pipeline.evaluation.comparison

# the app
cd news-intelligence-app && streamlit run app.py
```

## Where each specification requirement lives

| Spec | Requirement | File |
|---|---|---|
| §2 | Text cleaning | [pipeline/data/cleaning.py](pipeline/data/cleaning.py) |
| §2 | Splits, dedupe, label encoding | [pipeline/data/dataset.py](pipeline/data/dataset.py) |
| §2 | BIO/BILOU tags, subword alignment | [pipeline/data/bio_tags.py](pipeline/data/bio_tags.py) |
| §2 | BoW, TF-IDF | [pipeline/features/sparse.py](pipeline/features/sparse.py) |
| §2 | **Word2Vec** | [pipeline/features/word2vec.py](pipeline/features/word2vec.py) |
| §3 | EDA, all four sections | [pipeline/eda/run_eda.py](pipeline/eda/run_eda.py) |
| §4.1 | ML classifiers × 3 representations | [pipeline/models/classification/train_ml.py](pipeline/models/classification/train_ml.py) |
| §4.1 | From-scratch BiLSTM | [pipeline/models/classification/train_bilstm.py](pipeline/models/classification/train_bilstm.py) |
| §4.1 | DistilBERT | [pipeline/models/classification/train_distilbert.py](pipeline/models/classification/train_distilbert.py) |
| §4.2 | Rule-based NER | [news-intelligence-app/src/rules_ner.py](news-intelligence-app/src/rules_ner.py), scored by [baseline_rules.py](pipeline/models/ner/baseline_rules.py) |
| §4.2 | BiLSTM-CRF | [pipeline/models/ner/train_bilstm_crf.py](pipeline/models/ner/train_bilstm_crf.py) |
| §4.2 | BERT token classification | [pipeline/models/ner/train_bert.py](pipeline/models/ner/train_bert.py) |
| §4.3 | Extractive (TF-IDF + TextRank) | [pipeline/models/summarization/baseline_extractive.py](pipeline/models/summarization/baseline_extractive.py) |
| §4.3 | Seq2Seq + attention | [pipeline/models/summarization/train_seq2seq.py](pipeline/models/summarization/train_seq2seq.py) |
| §4.3 | T5 | [pipeline/models/summarization/train_t5.py](pipeline/models/summarization/train_t5.py) |
| §5 | Metrics | [pipeline/evaluation/metrics.py](pipeline/evaluation/metrics.py) |
| §5 | **Comparison table** | [pipeline/evaluation/comparison.py](pipeline/evaluation/comparison.py) |
| §6 | Streamlit UI | [news-intelligence-app/app.py](news-intelligence-app/app.py) |
| §7.1 | RDS logging | [src/db.py](news-intelligence-app/src/db.py), [schema.sql](deployment/rds/schema.sql) |
| §7.2 | S3 artifacts | [src/paths.py](news-intelligence-app/src/paths.py), [upload_models_to_s3.py](deployment/aws/upload_models_to_s3.py) |
| §7.3 | EC2 hosting | [deployment/aws/](deployment/aws/) |

## What the data actually looks like

From `python -m pipeline.eda.run_eda` over the full file
(`outputs/reports/eda_summary.json`):

| | |
|---|---|
| Raw rows | 113,762 |
| After cleaning | **97,223** |
| — removed, body under 200 chars | 14,437 |
| — removed, duplicate body | 2,096 |
| — removed, empty headline | 6 |
| Categories | 17 |
| Largest / smallest | sports 26,580 / adexperience 1 |
| Article length | mean 632 words, median 438 |
| Headline length | mean 10.5 words |
| Compression ratio | **median 2.4%** |
| Vocabulary (20k sample) | 129,042 terms; 49,705 at min_df ≥ 5 |

Two of these govern everything downstream.

**The imbalance.** `sports` has 26,580 articles and `kids` has 177. This is
why accuracy and macro-F1 diverge by about 12 points on every classifier,
and why the rarest categories score near zero whatever the architecture.

**The compression ratio.** A headline is 2.4% of its article. That is far
past what is normally called summarization — this is headline generation,
and it is why absolute ROUGE here (0.33 for T5) is not comparable to ROUGE
on paragraph-summarization benchmarks.

## Results

`python -m pipeline.evaluation.comparison` regenerates this from the
metrics files on disk, so it can never drift from the artifacts.

| Task | Family | Model | Features | Metric | Score |
|---|---|---|---|---|---|
| Classification | ML | TF-IDF + LogReg | TF-IDF | accuracy | **0.785** |
| Classification | ML | BoW + LogReg | BoW | accuracy | 0.743 |
| Classification | ML | BoW + Naive Bayes | BoW | accuracy | 0.732 |
| Classification | ML | Word2Vec + LogReg | Word2Vec | — | not trained |
| Classification | DL | BiLSTM | learned | — | weights present, metrics missing |
| Classification | Transformer | DistilBERT | wordpiece | accuracy | 0.766 |
| NER | Rule-based | Regex + gazetteer | patterns | entity F1 | not run |
| NER | DL | BiLSTM tagger | learned | macro F1 | 0.757 |
| NER | Transformer | BERT-base-cased | wordpiece | entity F1 | **0.778** |
| Summarization | Extractive | TF-IDF / TextRank | TF-IDF | ROUGE-1 | 0.170 |
| Summarization | DL | GRU seq2seq + attn | learned | ROUGE-1 | 0.085 |
| Summarization | Transformer | T5-small | sentencepiece | ROUGE-1 | **0.331** |

Note the classification result: **TF-IDF + logistic regression beats
DistilBERT** (0.785 vs 0.766). That is not a mistake and it is the most
interesting finding in the project. Topic classification on long articles
is largely a vocabulary problem, the transformer only saw the first 256
tokens of a 632-word mean article, and it was fine-tuned on a 15k
subsample. The cheap model wins and costs about a thousandth as much to
serve.

## Honest status

Four model checkpoints were lost before this repository was assembled —
BERT-NER, T5, the BiLSTM tagger and the seq2seq summarizer. Their training
code, configs, label maps, vocabularies and metrics all survive; only the
weight files are gone, because a Colab Drive mount reported the upload as
complete before it had finished. The comparison table marks those rows
`weights lost` rather than hiding them, and the training scripts here
reproduce them.

Also outstanding: the Word2Vec classification arm needs gensim installed to
run, and the AWS stack is scripted but not yet provisioned.

## Caveats that affect how the numbers read

- **NER scores measure agreement with spaCy**, not with a human. spaCy
  produced the silver labels, so it is the ceiling.
- **Classification label sets differ** across the three model families
  (18 / 16 / 15 categories) because each run filtered rare categories
  differently. Close, but not strictly like-for-like.
- **PENS has no Politics or Tech category** despite the spec's example
  wording; those articles sit in the `news` catch-all.
- **Scores are comparable down a task, never across one.** An accuracy of
  0.78 and a ROUGE-1 of 0.33 do not describe the same kind of success.

## Documentation

- [pipeline/README.md](pipeline/README.md) — run order, design decisions
- [deployment/README.md](deployment/README.md) — AWS runbook
- [VIVA_WALKTHROUGH.md](VIVA_WALKTHROUGH.md) — a file-by-file tour
- [news-intelligence-app/README.md](news-intelligence-app/README.md) — the app
