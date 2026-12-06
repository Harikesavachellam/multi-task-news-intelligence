# Viva walkthrough

A route through the code in the order that tells the story, with the point
of each file and the questions each one invites.

Have two things open: VS Code, and the app at `localhost:8501`.

---

## 1. Start with the shape of the repo (1 min)

Open the root `README.md`.

> "The project splits in two. `pipeline/` is the research code — cleaning,
> EDA, training, evaluation. `news-intelligence-app/` is what actually gets
> deployed. The dependency runs one way: the pipeline writes artifacts, the
> app reads them, and the app never imports from the pipeline. That matters
> because the app has to run on a CPU-only EC2 box without gensim, spaCy or
> the dataset."

**Likely question — "Why not keep it in one package?"**
Because the serving box would then have to install the whole training
stack. The app's `requirements.txt` has 12 entries; the pipeline needs
gensim, spaCy, datasets and seqeval on top. Separating them keeps the
deployment small and the startup fast.

---

## 2. `pipeline/config.py` — everything is traceable (2 min)

> "Every hyperparameter in the project is in one file, and each one has a
> comment saying which saved file it came from. The BiLSTM's architecture
> wasn't remembered — it was recovered from the tensor shapes inside the
> checkpoint."

Scroll to `BILSTM_CLS` and `BILSTM_NER`.

**Likely question — "How did you recover an architecture from a `.pt`?"**
A `.pt` is a zip archive. Reading the pickle index gives every tensor name
and shape. `embedding.weight` is `(223470, 128)` so the vocabulary is
223,470 and the embedding dimension is 128. `lstm.weight_ih_l0` is
`(512, 128)` and 512 is 4 × 128, the four LSTM gates, so the hidden size is
128. The presence of `_reverse` says bidirectional and `_l1` says two
layers. `fc.1` and `fc.3` are Linear layers at indices 1 and 3, so slots 0
and 2 hold modules with no parameters — a Dropout and a ReLU.

---

## 3. `pipeline/data/cleaning.py` — the decision most people get wrong (3 min)

Show the two functions side by side.

> "There are two cleaning levels, not one. `clean_text` keeps case and
> punctuation. `clean_for_bow` lowercases and strips everything
> non-alphabetic. NER, summarization and every transformer use the first;
> only BoW and TF-IDF use the second."

**Likely question — "Why not just lowercase everything?"**
Because casing is the strongest single signal a NER model has. "Apple" is
a company and "apple" is fruit. "May" is a month and "may" is a verb.
Lowercasing before NER throws that away before the first layer. It is also
why the classification model here is `distilbert-base-uncased` and the NER
model is `bert-base-cased` — different tasks, opposite requirements.

---

## 4. `pipeline/data/bio_tags.py` — show the test (3 min)

Run it live:

```powershell
python -c "import json; from pipeline.data.bio_tags import build_tag_vocabulary as b; print(b() == json.load(open('news-intelligence-app/artifacts/ner/bert/label_map.json')))"
```

It prints `True`.

> "This rebuilds the tag vocabulary from scratch and it matches the saved
> label map exactly — same 35 tags, same ids."

**Likely question — "Why 35 tags and not 37? You have 18 entity types."**
1 + 18 B-tags + 18 I-tags would be 37. But LANGUAGE and ORDINAL are always
a single token in this corpus — "English", "first" — so no I- continuation
was ever observed and none was created. The BiLSTM map has 36 because it
also reserves a `<pad>` tag. Both are constructible from the same function.

---

## 5. `pipeline/features/word2vec.py` — the third representation (3 min)

> "The spec asks for BoW, TF-IDF and Word2Vec. The first two are sparse and
> lexical — 50,000 columns, and 'car' and 'automobile' are as unrelated as
> 'car' and 'yoghurt'. Word2Vec is dense and semantic: 200 columns learned
> from shared context, so those two words end up near each other."

Point at the class implementing `fit` / `transform`.

> "It implements scikit-learn's interface, so it drops into the same
> `Pipeline` as `CountVectorizer`. The three-way comparison differs by one
> line, which is what keeps it a fair test — same classifier, only the
> representation changes."

**Likely question — "Does Word2Vec win?"**
Usually not on this task, and that is worth explaining rather than hiding.
Averaging word vectors discards word order and lets 800 common words drown
out the handful of rare ones that identify the category. It generalises
better to unseen vocabulary but trails TF-IDF on long-article topic
classification. The IDF-weighted averaging in `transform` recovers part of
the gap.

---

## 6. `pipeline/eda/run_eda.py` → the figures (4 min)

Open `outputs/eda/06_summarization_lengths.png`.

> "Median compression ratio is 2.4%. A headline is one fortieth of its
> article. This is not summarization in the usual sense — it is headline
> generation, and it is why ROUGE-1 of 0.33 is a good score here rather
> than a poor one."

Then `01_category_distribution.png`.

> "26,580 sports articles, 177 kids articles. That single fact explains why
> accuracy and macro-F1 differ by twelve points on every model we trained."

---

## 7. `pipeline/models/classification/train_ml.py` — the comparison (3 min)

> "Three representations × three classifiers, one loop. The important line
> is `_is_compatible`: Naive Bayes is excluded from Word2Vec."

**Likely question — "Why?"**
Multinomial Naive Bayes models counts, and multinomial likelihoods are
undefined for the negative values a Word2Vec vector contains. The usual
workaround — shifting the features to be non-negative — produces a number
that doesn't mean anything. Better to leave the cell empty and say why.

---

## 8. `pipeline/models/ner/train_bilstm_crf.py` — the CRF (4 min)

Scroll to `build_crf`.

> "A plain linear decoder picks the best tag for each token independently,
> so nothing stops it emitting `I-PERSON` straight after `B-ORG` — a
> sequence that can't be decoded into any entity. The CRF adds a learned
> transition score between every pair of tags, and Viterbi then picks the
> best whole sequence rather than the best tag at each position."

**Likely question — "What is `_log_partition` doing?"**
It is the forward algorithm. The CRF loss is the true path's score minus
the log-sum-exp over every possible path. There are `num_tags ** length`
paths, so they can't be enumerated — the normaliser is accumulated step by
step instead.

---

## 9. `pipeline/evaluation/comparison.py` — run it live (3 min)

```powershell
python -m pipeline.evaluation.comparison
```

> "This reads the metrics files on disk and builds the table, so it can't
> drift from the artifacts. Notice the rows marked `weights lost` — I'd
> rather show the gap than quietly drop those rows."

**Likely question — "TF-IDF beats DistilBERT. Isn't that wrong?"**
No, and it is the most interesting result here. Three reasons. Topic
classification on long articles is mostly a vocabulary problem, which is
exactly what TF-IDF is good at. DistilBERT only saw the first 256 tokens
of a 632-word mean article, so it read about 40% of each one. And it was
fine-tuned on a 15,008-row subsample to fit a Colab session, against the
full 90k for the linear model. The right conclusion isn't "transformers
are bad" — it's that the cheap model wins here and costs a thousandth as
much to serve.

---

## 10. The app (5 min)

`streamlit run app.py`, paste a news article, run the Intelligence Report.

Then open `news-intelligence-app/src/catalog.py`:

> "Every model is declared here, not hard-coded in the UI. DistilBERT has a
> fallback chain because its `final_model/` directory has a config and a
> tokenizer but no weights — so it falls back to `checkpoint-938`."

And `src/paths.py`:

> "One function resolves an artifact path. Locally it reads from disk; with
> `S3_BUCKET` set it downloads from S3 on first use. The app code is
> identical in both cases — that's the whole point of the seam."

---

## 11. Deployment (3 min)

Open `deployment/aws/nginx.conf`.

> "The two headers that matter are `Upgrade` and `Connection`. Streamlit is
> a WebSocket app — without them the page loads and then hangs on
> 'Connecting' forever. That's the single most common way this deployment
> is got wrong."

Then `deployment/aws/iam_policy.json`.

> "No access keys anywhere. The instance role supplies credentials through
> instance metadata, so they rotate automatically and there's nothing in
> the repo to leak. It's read-only — uploads happen from the training
> machine under a different policy, so a bug on the web-facing box can't
> overwrite a model every user is being served."

---

## Questions to be ready for

**"Where are your trained models?"**
Seven of twelve slots have weights on disk. Four were lost: a Colab Drive
mount reported the upload complete before it had finished, and the loss
wasn't caught until later. The training code, configs, label maps,
vocabularies and metrics all survive — only the weight files are gone.
`upload_models_to_s3.py` now carries a check for exactly that failure.

**"Did you train these yourself?"**
Be straight about the division. Say what you ran, where, and on what
subsample — the 938 steps per epoch in `trainer_state.json` is 15,008 rows,
not the full split, and the code documents that rather than implying a
full-corpus run.

**"Your NER F1 is 0.78 — how good is that really?"**
It measures agreement with spaCy, which produced the silver labels. PENS
has no gold NER annotation. So spaCy is the ceiling: a perfect score would
mean perfect imitation, not perfect extraction. The three NER systems are
comparable with each other, but none is comparable to a gold-standard
benchmark.

**"Why is the macro-F1 so much lower than the accuracy?"**
Class imbalance — 26,580 sports articles against 177 kids articles. The
model can do well on the two largest categories and poorly on twelve
others while accuracy stays high. That is why both numbers are reported.

**"What would you do next?"**
Retrain the four lost checkpoints, run the Word2Vec arm so the three-way
feature comparison is complete, and provision the AWS stack that is
scripted but not yet stood up.
