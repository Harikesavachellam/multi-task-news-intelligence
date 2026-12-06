"""From-scratch BiLSTM(-CRF) tagger for NER (spec section 4.2 [2]).

Configuration comes from ``config.BILSTM_NER``, whose values were read out
of ``artifacts/ner/bilstm/config.json``: vocab 216,680, 36 tags, embedding
128, hidden 128, max length 128, digits normalised.

The CRF is the interesting part of this file and is implemented here rather
than imported, because the specification asks for a from-scratch model.

Why a CRF helps at all. A plain linear decoder picks the best tag for each
token independently, so nothing stops it emitting ``I-PERSON`` straight
after ``B-ORG`` -- a sequence that cannot be decoded into any entity. A CRF
adds a learned transition score between every pair of tags, and Viterbi
decoding then picks the best *sequence* rather than the best tag at each
position. Invalid transitions acquire a large negative score during
training and stop appearing.

The saved checkpoint used ``use_crf: False`` (a plain linear decoder), so
that is the default here; ``--crf`` switches it on.

Run it:

    python -m pipeline.models.ner.train_bilstm_crf --limit 20000
    python -m pipeline.models.ner.train_bilstm_crf --limit 20000 --crf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter

from pipeline import config
from pipeline.data.bio_tags import build_tag_vocabulary

OUT_DIR = config.OUTPUT_DIR / "models" / "ner" / "bilstm"
SILVER_PATH = config.OUTPUT_DIR / "ner_silver" / "silver_bio.jsonl"

PAD_WORD_ID = config.BILSTM_NER["pad_word_id"]
UNK_WORD_ID = config.BILSTM_NER["unk_word_id"]
PAD_TAG_ID = config.BILSTM_NER["pad_tag_id"]

_DIGITS = re.compile(r"\d")

_TORCH_HINT = (
    "This script needs PyTorch:\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
)


def _require_torch():
    try:
        import torch
        from torch import nn
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_TORCH_HINT) from exc
    return torch, nn


def normalise(token: str) -> str:
    """Lowercase and map every digit to 0.

    "1997", "2024" and "1881" all become "0000". Dates and scores would
    otherwise fill the vocabulary with thousands of single-use numeric
    tokens, each with an untrained embedding, when the only thing the tagger
    needs to know is "this is a number".
    """
    token = token.lower()
    if config.BILSTM_NER["normalize_digits"]:
        token = _DIGITS.sub("0", token)
    return token


def build_vocabulary(documents, min_freq: int = 2) -> dict[str, int]:
    """Token -> id, with 0 reserved for padding and 1 for unknown words."""
    counter: Counter = Counter()
    for tokens in documents:
        counter.update(normalise(t) for t in tokens)

    vocabulary = {"<pad>": PAD_WORD_ID, "<unk>": UNK_WORD_ID}
    for token, count in counter.most_common():
        if count < min_freq:
            break
        vocabulary[token] = len(vocabulary)
    return vocabulary


# --------------------------------------------------------------------------
# CRF layer
# --------------------------------------------------------------------------

def build_crf(num_tags: int):
    """A linear-chain CRF: forward algorithm for loss, Viterbi for decoding."""
    torch, nn = _require_torch()

    class CRF(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # transitions[i, j] scores moving from tag i to tag j.
            self.transitions = nn.Parameter(torch.randn(num_tags, num_tags))
            self.start = nn.Parameter(torch.randn(num_tags))
            self.end = nn.Parameter(torch.randn(num_tags))

        def _score_sequence(self, emissions, tags, mask):
            """Score of the one true path: emissions plus transitions."""
            batch, length, _ = emissions.shape
            score = self.start[tags[:, 0]]
            score = score + emissions[:, 0].gather(
                1, tags[:, 0].unsqueeze(1)
            ).squeeze(1)

            for step in range(1, length):
                transition = self.transitions[tags[:, step - 1],
                                              tags[:, step]]
                emission = emissions[:, step].gather(
                    1, tags[:, step].unsqueeze(1)
                ).squeeze(1)
                # Masked positions contribute nothing, so padding cannot
                # change the score of a shorter sentence.
                score = score + (transition + emission) * mask[:, step]

            last = mask.sum(1).long() - 1
            final_tags = tags.gather(1, last.unsqueeze(1)).squeeze(1)
            return score + self.end[final_tags]

        def _log_partition(self, emissions, mask):
            """log-sum-exp over every possible path (the forward algorithm).

            Computing this explicitly is what makes the CRF trainable: the
            loss is the true path's score minus this normaliser, and there
            are num_tags ** length paths, so it must be accumulated
            step by step rather than enumerated.
            """
            batch, length, num = emissions.shape
            alpha = self.start.unsqueeze(0) + emissions[:, 0]

            for step in range(1, length):
                broadcast = (
                    alpha.unsqueeze(2)
                    + self.transitions.unsqueeze(0)
                    + emissions[:, step].unsqueeze(1)
                )
                next_alpha = torch.logsumexp(broadcast, dim=1)
                step_mask = mask[:, step].unsqueeze(1)
                alpha = step_mask * next_alpha + (1 - step_mask) * alpha

            return torch.logsumexp(alpha + self.end.unsqueeze(0), dim=1)

        def forward(self, emissions, tags, mask):
            """Negative log-likelihood, averaged over the batch."""
            log_likelihood = (
                self._score_sequence(emissions, tags, mask)
                - self._log_partition(emissions, mask)
            )
            return -log_likelihood.mean()

        def decode(self, emissions, mask):
            """Viterbi: the single highest-scoring tag sequence."""
            batch, length, num = emissions.shape
            score = self.start.unsqueeze(0) + emissions[:, 0]
            history = []

            for step in range(1, length):
                broadcast = score.unsqueeze(2) + self.transitions.unsqueeze(0)
                best_score, best_tag = broadcast.max(dim=1)
                best_score = best_score + emissions[:, step]
                step_mask = mask[:, step].unsqueeze(1)
                score = step_mask * best_score + (1 - step_mask) * score
                history.append(best_tag)

            score = score + self.end.unsqueeze(0)
            best_last = score.argmax(dim=1)

            lengths = mask.sum(1).long()
            paths = []
            for row in range(batch):
                tag = best_last[row].item()
                path = [tag]
                for step in range(lengths[row].item() - 2, -1, -1):
                    tag = history[step][row][tag].item()
                    path.append(tag)
                paths.append(path[::-1])
            return paths

    return CRF()


# --------------------------------------------------------------------------
# Tagger
# --------------------------------------------------------------------------

def build_model(vocab_size: int, num_tags: int, use_crf: bool):
    torch, nn = _require_torch()

    settings = config.BILSTM_NER

    class BiLSTMTagger(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(
                vocab_size, settings["embedding_dim"],
                padding_idx=PAD_WORD_ID,
            )
            self.lstm = nn.LSTM(
                settings["embedding_dim"],
                settings["hidden_dim"],
                bidirectional=True,
                batch_first=True,
            )
            self.dropout = nn.Dropout(0.3)
            # Unlike the classifier, this projects at *every* timestep --
            # tagging needs one decision per token, not one per document.
            self.fc = nn.Linear(settings["hidden_dim"] * 2, num_tags)
            self.crf = build_crf(num_tags) if use_crf else None

        def emissions(self, input_ids):
            encoded, _ = self.lstm(self.embedding(input_ids))
            return self.fc(self.dropout(encoded))

        def forward(self, input_ids, tags=None, mask=None):
            scores = self.emissions(input_ids)
            if self.crf is None or tags is None:
                return scores
            return self.crf(scores, tags, mask)

        def decode(self, input_ids, mask):
            scores = self.emissions(input_ids)
            if self.crf is not None:
                return self.crf.decode(scores, mask)
            return scores.argmax(-1).tolist()

    return BiLSTMTagger()


# --------------------------------------------------------------------------
# Data and training
# --------------------------------------------------------------------------

def load_silver(limit: int | None):
    if not SILVER_PATH.exists():
        raise FileNotFoundError(
            f"{SILVER_PATH} not found. Generate it first:\n"
            f"  python -m pipeline.data.silver_labels"
        )
    records = []
    with SILVER_PATH.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if limit is not None and index >= limit:
                break
            records.append(json.loads(line))
    return records


def encode_record(record, vocabulary, tag_map, max_len):
    """Pad token ids with 0 and tag ids with the <pad> tag id (1)."""
    tokens = record["tokens"][:max_len]
    tags = record["tags"][:max_len]

    ids = [vocabulary.get(normalise(t), UNK_WORD_ID) for t in tokens]
    tag_ids = [tag_map.get(t, tag_map["O"]) for t in tags]
    mask = [1] * len(ids)

    padding = max_len - len(ids)
    return (
        ids + [PAD_WORD_ID] * padding,
        tag_ids + [PAD_TAG_ID] * padding,
        mask + [0] * padding,
    )


def train(records, use_crf: bool, epochs: int) -> dict:
    torch, nn = _require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    settings = config.BILSTM_NER
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device} | CRF: {use_crf}")

    split = int(len(records) * 0.9)
    train_records, val_records = records[:split], records[split:]

    vocabulary = build_vocabulary(r["tokens"] for r in train_records)
    tag_map = build_tag_vocabulary(include_pad=True)
    print(f"vocabulary {len(vocabulary):,} | tags {len(tag_map)}")

    def make_loader(subset, shuffle):
        encoded = [
            encode_record(r, vocabulary, tag_map, settings["max_len"])
            for r in subset
        ]
        tensors = [
            torch.tensor([e[i] for e in encoded],
                         dtype=torch.long if i < 2 else torch.float)
            for i in range(3)
        ]
        return DataLoader(TensorDataset(*tensors),
                          batch_size=settings["batch_size"], shuffle=shuffle)

    train_loader = make_loader(train_records, True)
    val_loader = make_loader(val_records, False)

    model = build_model(len(vocabulary), len(tag_map), use_crf).to(device)
    optimiser = torch.optim.Adam(model.parameters(),
                                 lr=settings["learning_rate"])
    # Padded positions must not contribute to the loss, or the model learns
    # mostly to predict <pad> -- the overwhelming majority of positions.
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_TAG_ID)

    history = []
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for ids, tags, mask in train_loader:
            ids, tags, mask = ids.to(device), tags.to(device), mask.to(device)
            optimiser.zero_grad()
            if use_crf:
                loss = model(ids, tags, mask)
            else:
                logits = model(ids)
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)), tags.reshape(-1)
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            running += loss.item()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for ids, tags, mask in val_loader:
                ids, tags, mask = (ids.to(device), tags.to(device),
                                   mask.to(device))
                predictions = model.decode(ids, mask)
                for row, path in enumerate(predictions):
                    length = int(mask[row].sum().item())
                    gold = tags[row][:length].tolist()
                    for p, g in zip(path[:length], gold):
                        correct += int(p == g)
                        total += 1

        entry = {
            "epoch": epoch,
            "train_loss": running / max(1, len(train_loader)),
            "val_token_accuracy": correct / max(1, total),
        }
        history.append(entry)
        print(
            f"epoch {epoch}  loss {entry['train_loss']:.4f}  "
            f"token-acc {entry['val_token_accuracy']:.4f}"
        )
        torch.save({"model_state_dict": model.state_dict()},
                   OUT_DIR / "best_model.pt")

    (OUT_DIR / "vocab.json").write_text(json.dumps(vocabulary),
                                        encoding="utf-8")
    (OUT_DIR / "label_map.json").write_text(json.dumps(tag_map, indent=4),
                                            encoding="utf-8")
    (OUT_DIR / "config.json").write_text(
        json.dumps({
            "vocab_size": len(vocabulary),
            "num_tags": len(tag_map),
            "embedding_dim": settings["embedding_dim"],
            "hidden_dim": settings["hidden_dim"],
            "max_len": settings["max_len"],
            "pad_word_id": PAD_WORD_ID,
            "unk_word_id": UNK_WORD_ID,
            "pad_tag_id": PAD_TAG_ID,
            "normalize_digits": settings["normalize_digits"],
            "use_crf": use_crf,
        }, indent=4),
        encoding="utf-8",
    )
    (OUT_DIR / "history.json").write_text(json.dumps(history, indent=2),
                                          encoding="utf-8")
    print(f"Artifacts -> {OUT_DIR}")
    return {"history": history}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=20_000)
    parser.add_argument("--epochs", type=int,
                        default=config.BILSTM_NER["epochs"])
    parser.add_argument("--crf", action="store_true",
                        help="add the CRF decoding layer")
    args = parser.parse_args(argv)

    records = load_silver(args.limit)
    print(f"{len(records):,} tagged articles")
    train(records, args.crf, args.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
