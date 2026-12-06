"""Turn entity spans into token-level BIO tags, and align them to subwords.

PENS ships no gold NER annotation, so spaCy's ``en_core_web_sm`` supplies
"silver" labels. This is stated everywhere it matters because it changes how
the NER numbers must be read: an F1 of 0.76 means *76% agreement with spaCy*,
not 76% agreement with a human annotator. The transformer can therefore never
beat spaCy on this data -- the ceiling is spaCy itself.

Two conversions live here, and they are different problems:

1. character spans -> word-level BIO tags   (``spans_to_bio``)
   Needed by the BiLSTM, which consumes whole words.

2. word-level BIO tags -> subword labels    (``align_labels_to_subwords``)
   Needed by BERT, which splits "Volkswagen" into several wordpieces. Only
   the first piece of each word carries the label; the rest get -100 so the
   loss function ignores them. Labelling every piece would count a long word
   several times and quietly bias the model toward long entity names.
"""

from __future__ import annotations

from dataclasses import dataclass

from pipeline import config


@dataclass(frozen=True)
class EntitySpan:
    """One entity, in character offsets over the original text."""

    start: int
    end: int
    label: str
    text: str = ""


def iter_spacy_entities(doc) -> list[EntitySpan]:
    """Extract entity spans from a spaCy ``Doc``, keeping known types only."""
    return [
        EntitySpan(ent.start_char, ent.end_char, ent.label_, ent.text)
        for ent in doc.ents
        if ent.label_ in config.NER_ENTITY_TYPES
    ]


def spans_to_bio(
    tokens: list[str],
    offsets: list[tuple[int, int]],
    spans: list[EntitySpan],
) -> list[str]:
    """Assign a BIO tag to every token.

    ``offsets[i]`` is the (start, end) character range of ``tokens[i]`` in the
    source text. A token belongs to a span when it overlaps it at all, which
    tolerates the small boundary disagreements between spaCy's tokenizer and
    ours -- requiring exact equality would silently drop entities.
    """
    tags = ["O"] * len(tokens)

    for span in spans:
        first = True
        for index, (start, end) in enumerate(offsets):
            if end <= span.start or start >= span.end:
                continue                      # no overlap
            tags[index] = f"{'B' if first else 'I'}-{span.label}"
            first = False

    return tags


def bio_to_spans(
    tokens: list[str], tags: list[str]
) -> list[tuple[str, str, int, int]]:
    """Inverse of ``spans_to_bio``: collapse BIO tags back into entities.

    Returns ``(text, label, first_token_index, last_token_index)`` tuples.
    Tolerates a malformed sequence where ``I-ORG`` appears with no preceding
    ``B-ORG``; a model's raw output is frequently invalid that way, and
    dropping those tokens would understate its recall.
    """
    entities: list[tuple[str, str, int, int]] = []
    current_label: str | None = None
    start_index = 0

    def flush(end_index: int) -> None:
        if current_label is not None:
            text = " ".join(tokens[start_index:end_index + 1])
            entities.append((text, current_label, start_index, end_index))

    for index, tag in enumerate(tags):
        if tag == "O" or tag == "<pad>":
            flush(index - 1)
            current_label = None
            continue

        prefix, _, label = tag.partition("-")
        if prefix == "B" or current_label != label:
            flush(index - 1)
            current_label = label
            start_index = index

    flush(len(tags) - 1)
    return entities


# LANGUAGE and ORDINAL are always a single token in this corpus ("English",
# "first"), so no I- continuation tag was ever observed for them and none was
# created. That is why the saved maps hold 35 and 36 tags rather than the 37
# a naive 1 + 18B + 18I would give. Hard-coding the exclusion here keeps the
# vocabulary builder consistent with the checkpoints on disk.
SINGLE_TOKEN_TYPES = ("LANGUAGE", "ORDINAL")


def build_tag_vocabulary(
    entity_types=config.NER_ENTITY_TYPES,
    include_pad: bool = False,
    skip_inside_for=SINGLE_TOKEN_TYPES,
) -> dict[str, int]:
    """Build the BIO tag -> id map.

    ``include_pad`` reproduces the BiLSTM's 36-tag map (O, <pad>, then B/I per
    type); leaving it out reproduces BERT's 35-tag map. The two saved models
    genuinely use different maps, so both must be constructible here.
    """
    tags = ["O"]
    if include_pad:
        tags.append("<pad>")
    tags += [f"B-{t}" for t in entity_types]
    tags += [
        f"I-{t}" for t in entity_types if t not in set(skip_inside_for)
    ]
    return {tag: index for index, tag in enumerate(tags)}


def align_labels_to_subwords(
    word_labels: list[int],
    word_ids: list[int | None],
    ignore_index: int = config.BERT_NER["ignore_index"],
    label_all_subwords: bool = False,
) -> list[int]:
    """Project word-level label ids onto a transformer's subword sequence.

    ``word_ids`` comes from a fast tokenizer's ``encoding.word_ids()``: one
    entry per subword, holding the index of the word it came from, or None
    for special tokens such as [CLS] and [SEP].
    """
    aligned: list[int] = []
    previous_word: int | None = None

    for word_id in word_ids:
        if word_id is None:
            aligned.append(ignore_index)            # [CLS] / [SEP] / [PAD]
        elif word_id != previous_word:
            aligned.append(word_labels[word_id])    # first piece of the word
        elif label_all_subwords:
            aligned.append(word_labels[word_id])
        else:
            aligned.append(ignore_index)            # continuation piece
        previous_word = word_id

    return aligned
