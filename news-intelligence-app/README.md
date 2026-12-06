# Multi-Task News Intelligence System

A single Streamlit application over three NLP tasks — **classification**, **named
entity recognition** and **summarization** — each served by three model families:
a classical baseline, a deep model built from scratch, and a fine-tuned
pretrained transformer. Trained on the Microsoft PENS news corpus (113,704
articles, 15 usable categories).

On top of the raw model outputs sits a **business lens** that reads the same
prediction the way each of the project's six target audiences needs it.

---

## What the app does

| Task | Classical baseline | From-scratch deep model | Pretrained transformer |
|---|---|---|---|
| Classification | BoW / TF-IDF + LogReg, BoW + Naive Bayes | 2-layer BiLSTM, learned 128-d embeddings | DistilBERT, fine-tuned |
| NER | Rule-based regex + gazetteer | BiLSTM token tagger | BERT-base-cased, fine-tuned |
| Summarization | TF-IDF sentence ranker | GRU encoder-decoder with attention | T5, fine-tuned |

Pick a task, pick a family, pick a model, paste an article. Or choose
**Intelligence Report** to run all three at once and get a combined briefing.

### Business use cases

The sidebar's *Business use case* selector reframes the output for one of six
audiences from the project brief:

1. **Enterprise News Monitoring** — regulation, competitor moves, market trends
2. **Brand & Reputation Risk** — crisis, negative sentiment, positive PR
3. **Financial Due Diligence & KYC** — sanctions, legal proceedings, performance
4. **E-Learning Content Intelligence** — AI, Cloud, Cybersecurity domains
5. **Regulatory & Policy Tracking** — new obligations, enforcement, consultations
6. **Sales & CRM Customer Intelligence** — expansion, M&A, churn risk

Each produces a business label, a severity (`critical` / `elevated` / `routine` /
`informational`), the trigger terms that fired, the entities that matter for that
audience, and a recommended action. This is deterministic post-processing over
the model outputs — not another model.

---

## Project layout

```
news-intelligence-app/
├── app.py                  Streamlit UI: input, selectors, rendering
├── requirements.txt
├── .env.example
└── src/
    ├── catalog.py          Declarative registry: 9 model slots, artifact paths
    ├── registry.py         Cached loaders, architecture reconstruction, availability
    ├── contracts.py        One uniform contract per task + timing + logging
    ├── business.py         The six business use-case lenses
    ├── rules_ner.py        Rule-based NER baseline (no weights needed)
    ├── extractive.py       TF-IDF extractive summarizer
    ├── paths.py            Artifact resolution: local disk, then S3
    └── db.py               Inference logging: RDS, with SQLite fallback
```

### Design notes

**The UI never touches a model.** It calls `contracts.run(task, family, entry,
text)` and gets back the same shape regardless of which of the nine models
served the request. That is what makes the family selector meaningful.

**Models are offered only if their weights exist.** `registry.availability()`
checks the actual files at startup, so a missing checkpoint shows as
*unavailable* with a reason instead of crashing the app. The **Model inventory**
tab shows all nine slots and their live status.

**The BiLSTM classifier architecture was recovered from its checkpoint.** The
original training code was lost, so `registry.load_bilstm_classifier` infers
every layer from the saved tensor shapes:

```
Embedding(223470, 128)
LSTM(128, 128, num_layers=2, bidirectional=True)
fc = Sequential(Dropout, Linear(256 → 128), ReLU, Linear(128 → 16))
```

The one thing the shapes do not pin down is how the 256-d vector reaching the
head is formed — concatenated final forward/backward hidden states, or a mean
pool over outputs. Both give 256 dims. **Advanced options → BiLSTM pooling**
switches between them; keep whichever agrees with the recorded metrics.

---

## Setup

### Local

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm      # optional; a blank pipeline is used
```

Put the model tree under `artifacts/` so it looks like:

```
artifacts/
├── classification/{ml,bilstm,distilbert}/...
├── ner/{bert,bilstm}/...
└── summarization/{extractive,seq2seq,t5}/...
```

Then:

```bash
streamlit run app.py
```

### Colab

Symlink `artifacts/` straight at the Drive model folder — no copying:

```python
import os
os.makedirs('/content/news-intelligence-app', exist_ok=True)
os.symlink('/content/drive/MyDrive/News_Intelligence/01_models',
           '/content/news-intelligence-app/artifacts')
```

### AWS EC2 (project spec §7.3)

```bash
sudo apt update && sudo apt install -y python3-venv nginx
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

export S3_BUCKET=my-news-intelligence-models
export AWS_REGION=ap-south-1
export DB_URL='postgresql+psycopg2://appuser:...@my-rds...:5432/newsdb'

streamlit run app.py --server.port 8501 --server.headless true
```

Use a `t3.large` or larger — a `t2.micro` cannot hold BERT, T5 and a 350 MB
BiLSTM in 1 GB of RAM. Attach an **IAM instance role** for S3 rather than static
keys. Put Nginx in front on port 80, open 80/443 to the world, restrict SSH to
your own IP, and allow the RDS port **only** from the EC2 security group.

---

## Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `ARTIFACT_ROOT` | `artifacts` | Local model directory |
| `S3_BUCKET` | unset | Pull missing artifacts from S3 |
| `S3_PREFIX` | `nlp-multitask/models` | Key prefix in the bucket |
| `AWS_REGION` | `ap-south-1` | Region for the S3 client |
| `DB_URL` | SQLite fallback | SQLAlchemy URL for the RDS log |
| `LOG_DB_DIR` | `.` | Where the SQLite fallback file lives |
| `APP_USER` | `analyst` | Default analyst name in the sidebar |

See `.env.example`. Never commit a real `.env`.

---

## Inference log schema (spec §7.1)

Table `inference_log`, created automatically on first use:

| Column | Type | Notes |
|---|---|---|
| `id` | integer | primary key |
| `username` | varchar(120) | from the sidebar |
| `ts` | timestamp | UTC |
| `task_type` | varchar(32) | `classification` / `ner` / `summarization` / `intelligence_report` |
| `model_family` | varchar(48) | From-Scratch ML / DL / Pretrained Transformer |
| `model_name` | varchar(96) | e.g. `DistilBERT (fine-tuned)` |
| `input_chars` | integer | |
| `input_tokens` | integer | whitespace/punctuation tokens |
| `predicted_label` | varchar(64) | classification only |
| `confidence` | float | classification only |
| `entity_count` | integer | NER only |
| `summary_length` | integer | summarization only |
| `latency_ms` | float | wall-clock inference time |
| `error_flag` | boolean | |
| `error_message` | varchar(512) | truncated |
| `business_use_case` | varchar(64) | selected lens |
| `business_label` | varchar(64) | derived signal |
| `business_severity` | varchar(16) | derived severity |

Logging failures are swallowed deliberately — a database outage degrades
observability, never predictions.

---

## Current model status

Six of the nine slots are servable; four checkpoints were lost to an
interrupted Google Drive upload and need retraining.

| Model | Status |
|---|---|
| TF-IDF + LogReg, BoW + LogReg, BoW + NB | ready — accuracy 0.785 / 0.743 / 0.732 |
| BiLSTM classifier | ready — architecture recovered; no recorded metrics yet |
| DistilBERT classifier | ready via `checkpoints/checkpoint-938` — accuracy 0.766 |
| Rule-based NER | ready — no weights needed |
| Extractive summarizer | ready — ROUGE-1 0.170 |
| BiLSTM NER | **retrain** — scored micro-F1 0.834, checkpoint lost |
| BERT NER | **retrain** — scored micro-F1 0.778, no weights in any checkpoint |
| Seq2Seq summarizer | **retrain** — scored ROUGE-1 0.085, checkpoint never saved |
| T5 summarizer | **retrain** — reached ROUGE-1 0.365 at epoch 1 of 3, interrupted |

### Known caveats to state in any write-up

- The BIO entity tags were generated by **spaCy**, not hand-labelled — PENS has
  no entity annotations. Both learned NER models are therefore distilling
  spaCy's output, and their F1 measures *agreement with spaCy*, not ground-truth
  accuracy.
- "Summarization" here is **headline generation** (article body → headline),
  because PENS ships headlines rather than summaries. ROUGE values should be
  read with that in mind.
- The three classification models were trained on **different label sets** —
  18, 16 and 15 classes respectively. Accuracies are not strictly comparable
  until they are retrained on one consistent label space.
- `Word2Vec` / GloVe features are not yet implemented, so the required
  BoW vs TF-IDF vs Word2Vec comparison currently covers only the first two.
