"""Generate silver NER annotations with spaCy (spec section 2, NER labels).

PENS has no gold entity annotation, so there is nothing to train a NER model
on until we make something. The standard answer is distant/silver
supervision: run an existing tagger over the corpus and treat its output as
the training target.

What that buys and what it costs, stated plainly because it governs how
every NER number in this project must be read:

* buys  -- 113k labelled articles for free, in the right domain, with
           consistent tagging and 18 entity types
* costs -- the ceiling is spaCy. A model that agreed with spaCy perfectly
           would score F1 1.0 here while inheriting every one of spaCy's
           mistakes. So "BERT reaches 0.76 F1" means "BERT reproduces 76% of
           spaCy's decisions", not "BERT is 76% correct".

The rule-based baseline in ``models/ner/baseline_rules.py`` is scored
against the same silver labels, so the three NER systems remain comparable
with each other even though none is comparable to a gold-standard result.

Run it:

    python -m pipeline.data.silver_labels --nrows 20000
"""

from __future__ import annotations

import argparse
import json
import sys

from pipeline import config
from pipeline.data.bio_tags import (
    build_tag_vocabulary,
    iter_spacy_entities,
    spans_to_bio,
)
from pipeline.data.dataset import clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "ner_silver"

_SPACY_HINT = (
    "This step needs spaCy and its small English model:\n"
    "  pip install spacy\n"
    "  python -m spacy download en_core_web_sm"
)


def _load_spacy():
    try:
        import spacy
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_SPACY_HINT) from exc

    try:
        # The parser and lemmatiser are not needed for NER and are the
        # slowest components; disabling them roughly triples throughput.
        return spacy.load(config.SPACY_MODEL,
                          disable=["parser", "lemmatizer", "tagger"])
    except OSError as exc:                           # pragma: no cover
        raise OSError(_SPACY_HINT) from exc


def tag_documents(texts, batch_size: int = 64, n_process: int = 1):
    """Yield ``(tokens, bio_tags)`` for each input text.

    Uses ``nlp.pipe`` rather than calling ``nlp(text)`` in a loop: batching
    is several times faster, and on a 113k-article corpus that is the
    difference between twenty minutes and two hours.
    """
    nlp = _load_spacy()

    for doc in nlp.pipe(texts, batch_size=batch_size, n_process=n_process):
        tokens = [token.text for token in doc]
        offsets = [
            (token.idx, token.idx + len(token.text)) for token in doc
        ]
        tags = spans_to_bio(tokens, offsets, iter_spacy_entities(doc))
        yield tokens, tags


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--max-chars", type=int, default=2000,
                        help="truncate each body before tagging")
    parser.add_argument("--n-process", type=int, default=1)
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows))
    texts = frame["body_clean"].str.slice(0, args.max_chars).tolist()
    print(f"Tagging {len(texts):,} articles with {config.SPACY_MODEL}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    destination = OUT_DIR / "silver_bio.jsonl"
    tag_counts: dict[str, int] = {}

    with destination.open("w", encoding="utf-8") as handle:
        for index, (tokens, tags) in enumerate(
            tag_documents(texts, n_process=args.n_process), start=1
        ):
            handle.write(
                json.dumps({"tokens": tokens, "tags": tags}) + "\n"
            )
            for tag in tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            if index % 5000 == 0:
                print(f"  {index:,} articles")

    label_map = build_tag_vocabulary(include_pad=False)
    (OUT_DIR / "label_map.json").write_text(
        json.dumps(label_map, indent=4), encoding="utf-8"
    )
    (OUT_DIR / "tag_counts.json").write_text(
        json.dumps(dict(sorted(tag_counts.items())), indent=2),
        encoding="utf-8",
    )

    entity_tokens = sum(v for k, v in tag_counts.items() if k != "O")
    total = sum(tag_counts.values())
    print(f"\n{destination}")
    print(f"  {total:,} tokens, {entity_tokens:,} inside an entity "
          f"({entity_tokens / max(1, total):.1%})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
