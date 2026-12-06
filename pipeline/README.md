# Pipeline — data, EDA, training, evaluation

Everything that happens *before* the app runs. The app
(`news-intelligence-app/`) never imports from here; it only reads the
artifacts this pipeline writes. That one-way dependency is deliberate — the
app has to deploy to a CPU-only EC2 box without gensim, spaCy or the
dataset coming along.

```
pipeline/
├── config.py                 every path, split and hyperparameter
├── data/
│   ├── cleaning.py           two cleaning levels, and why they differ
│   ├── dataset.py            load, clean, stratified 80/10/10 split
│   ├── bio_tags.py           spans <-> BIO, subword alignment
│   └── silver_labels.py      spaCy NER -> training labels
├── features/
│   ├── sparse.py             BoW and TF-IDF
│   └── word2vec.py           Word2Vec document vectors
├── eda/run_eda.py            all four EDA sections, writes PNGs + JSON
├── models/
│   ├── classification/  train_ml.py · train_bilstm.py · train_distilbert.py
│   ├── ner/             baseline_rules.py · train_bilstm_crf.py · train_bert.py
│   └── summarization/   baseline_extractive.py · train_seq2seq.py · train_t5.py
└── evaluation/
    ├── metrics.py            one implementation per metric, shared
    └── comparison.py         builds the comparison table
```

## Run order

Every script takes `--nrows` or `--limit` so the whole pipeline can be
exercised on a few thousand rows in minutes before committing to a full
run.

```bash
# 1. splits  (writes outputs/splits/)
python -m pipeline.data.dataset

# 2. EDA     (writes outputs/eda/*.png and outputs/reports/eda_summary.json)
python -m pipeline.eda.run_eda

# 3. NER labels, needed by both NER models
python -m pipeline.data.silver_labels --nrows 20000

# 4. training — classification
python -m pipeline.models.classification.train_ml
python -m pipeline.models.classification.train_bilstm
python -m pipeline.models.classification.train_distilbert

# 5. training — NER
python -m pipeline.models.ner.baseline_rules
python -m pipeline.models.ner.train_bilstm_crf --crf
python -m pipeline.models.ner.train_bert

# 6. training — summarization
python -m pipeline.models.summarization.baseline_extractive
python -m pipeline.models.summarization.train_seq2seq
python -m pipeline.models.summarization.train_t5

# 7. the comparison table
python -m pipeline.evaluation.comparison
```

Run from the repository root — the modules are imported as
`pipeline.*`, so the root has to be on `sys.path`, which `python -m` from
here handles.

## What runs without a GPU, and without extra installs

| Script | Needs | Runs today |
|---|---|---|
| `data.dataset` | pandas | yes |
| `eda.run_eda` | pandas, matplotlib | yes |
| `models.classification.train_ml` | scikit-learn | yes (Word2Vec arm needs gensim) |
| `models.summarization.baseline_extractive` | scikit-learn | yes |
| `evaluation.comparison` | — | yes |
| `data.silver_labels` | spaCy + `en_core_web_sm` | needs install |
| `models.ner.baseline_rules` | silver labels | after the above |
| the five neural scripts | torch / transformers, GPU for speed | needs install |

The dependency imports are lazy on purpose: `train_bilstm.py` can be
opened, read and `--help`-ed without PyTorch present, and tells you the
exact install command if you try to run it.

## Design decisions worth knowing

**Two cleaning levels.** `clean_text` keeps case and punctuation and is used
for NER, summarization and every transformer. `clean_for_bow` lowercases
and strips everything non-alphabetic and is used only for BoW and TF-IDF.
Applying the aggressive one everywhere is the most common preprocessing
mistake in this kind of project — lowercasing an article destroys the main
signal a NER model has for finding a proper noun.

**Splits are computed once and written to disk.** Every model must be scored
on the same held-out set or the comparison table means nothing. Scripts
read the saved split; they never recompute it.

**Hyperparameters were recovered, not invented.** Every value in `config.py`
was read back out of a saved config or checkpoint, and the comment says
which file. `build_tag_vocabulary()` reproduces both saved NER label maps
exactly — 35 tags for BERT, 36 for the BiLSTM — including the id ordering.

**One ROUGE implementation.** The T5 trainer scores itself with the same
function as the extractive baseline, so the three summarization rows in the
comparison table are genuinely comparable.

## Known gaps, stated rather than hidden

- **NER scores measure agreement with spaCy**, which supplied the silver
  labels. spaCy is the ceiling; a perfect score would mean perfect
  imitation, not perfect extraction.
- **"Summarization" is headline generation.** The target is about 2% of the
  body length, so absolute ROUGE sits far below what these models score on
  paragraph-length benchmarks.
- **The classification label sets differ** — 18 categories for the ML
  models, 16 for the BiLSTM, 15 for DistilBERT, because each run filtered
  rare categories differently. Their accuracies are close but not
  strictly like-for-like.
- **The extractive baseline here reports ROUGE-1 ≈ 0.10**, against 0.17 in
  the saved artifact. The saved run used spaCy's sentencizer; this module
  uses a regex splitter to stay dependency-free. Same method, slightly
  worse sentence boundaries.
- **PENS has no Politics or Tech category** despite the spec's example
  wording; those articles fall into the `news` catch-all.
