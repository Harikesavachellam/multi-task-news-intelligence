"""From-scratch GRU seq2seq with attention (spec section 4.3 [2]).

The architecture mirrors ``news-intelligence-app/src/registry.py`` exactly
-- same module names, same shapes -- so a checkpoint written here loads in
the app with ``strict=True``. Hyperparameters come from
``artifacts/summarization/seq2seq/config.json``: embedding 128, hidden 128,
source length 200, target length 45, source vocabulary 40,000, target
vocabulary 10,465, special tokens pad/unk/bos/eos = 0/1/2/3.

Three design points worth explaining.

**Two vocabularies, not one.** The source is an article body and the target
is a headline. Headlines use a much smaller, more formulaic vocabulary, so
a shared 40k softmax would spend most of its capacity on words that can
never be generated. Separate vocabularies cut the output layer to 10,465
rows and train faster for the same quality.

**Bahdanau (additive) attention.** Without it the decoder sees the article
only through one fixed 128-dimensional vector, and after 200 tokens that
bottleneck is the binding constraint. Attention lets each generated word
look back at the whole encoder output and pick what it needs.

**Teacher forcing with a decaying ratio.** Early in training the decoder is
fed the true previous word, or it never learns anything; later it is fed
its own prediction, or it never learns to recover from its own mistakes.
The ratio starts at 0.5 and decays, which is the scheduled sampling the
specification mentions.

Honest caveat: this model reaches ROUGE-1 0.085, below the extractive
baseline. That is the expected outcome -- a 128-unit GRU trained for a few
epochs on 90k pairs has nowhere near the capacity to generate fluent
headlines, which is exactly the argument for the pretrained transformer.

Run it:

    python -m pipeline.models.summarization.train_seq2seq --nrows 20000
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter

from pipeline import config
from pipeline.data.cleaning import simple_tokenise
from pipeline.data.dataset import build_splits, clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "models" / "summarization" / "seq2seq"

PAD, UNK, BOS, EOS = 0, 1, 2, 3
SPECIALS = {"<pad>": PAD, "<unk>": UNK, "<bos>": BOS, "<eos>": EOS}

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


def build_vocabulary(texts, max_size: int) -> dict[str, int]:
    """Most frequent tokens up to ``max_size``, after the four specials."""
    counter: Counter = Counter()
    for text in texts:
        counter.update(simple_tokenise(text))

    vocabulary = dict(SPECIALS)
    for token, _ in counter.most_common(max_size - len(SPECIALS)):
        vocabulary[token] = len(vocabulary)
    return vocabulary


def encode(text, vocabulary, max_len, add_bos_eos=False):
    ids = [vocabulary.get(t, UNK) for t in simple_tokenise(text)]
    if add_bos_eos:
        ids = [BOS] + ids[: max_len - 2] + [EOS]
    else:
        ids = ids[:max_len]
    return ids + [PAD] * (max_len - len(ids))


def build_model(src_vocab_size: int, tgt_vocab_size: int):
    """Encoder, additive attention and decoder, matching the app."""
    torch, nn = _require_torch()

    settings = config.SEQ2SEQ
    emb_dim = settings["emb_dim"]
    hidden_dim = settings["hidden_dim"]

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(src_vocab_size, emb_dim,
                                          padding_idx=PAD)
            self.gru = nn.GRU(emb_dim, hidden_dim, bidirectional=True,
                              batch_first=True)
            # The decoder is single-direction, so the encoder's two final
            # states must be projected back down to one hidden vector.
            self.fc = nn.Linear(hidden_dim * 2, hidden_dim)

        def forward(self, ids):
            outputs, hidden = self.gru(self.embedding(ids))
            hidden = torch.tanh(
                self.fc(torch.cat((hidden[-2], hidden[-1]), dim=1))
            )
            return outputs, hidden

    class Attention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.W_e = nn.Linear(hidden_dim * 2, hidden_dim, bias=True)
            self.v = nn.Linear(hidden_dim, 1, bias=False)

        def forward(self, hidden, encoder_keys, mask):
            energy = torch.tanh(self.W_h(hidden).unsqueeze(1) + encoder_keys)
            scores = self.v(energy).squeeze(2)
            # Padding positions are pushed to the dtype minimum so softmax
            # gives them zero weight. Leaving them in lets the decoder
            # attend to padding, which quietly degrades every output.
            scores = scores.masked_fill(
                mask == 0, torch.finfo(energy.dtype).min
            )
            return torch.softmax(scores, dim=1)

    class Decoder(nn.Module):
        def __init__(self, attention) -> None:
            super().__init__()
            self.embedding = nn.Embedding(tgt_vocab_size, emb_dim,
                                          padding_idx=PAD)
            self.attention = attention
            self.gru = nn.GRU((hidden_dim * 2) + emb_dim, hidden_dim,
                              batch_first=True)
            # The output layer sees the GRU state, the attention context and
            # the embedding of the previous word -- all three, concatenated.
            self.fc_out = nn.Linear((hidden_dim * 3) + emb_dim,
                                    tgt_vocab_size)

        def forward(self, token, hidden, encoder_outputs, encoder_keys, mask):
            embedded = self.embedding(token.unsqueeze(1))
            weights = self.attention(hidden, encoder_keys, mask).unsqueeze(1)
            weighted = torch.bmm(weights, encoder_outputs)
            output, hidden = self.gru(
                torch.cat((embedded, weighted), dim=2), hidden.unsqueeze(0)
            )
            prediction = self.fc_out(
                torch.cat(
                    (output.squeeze(1), weighted.squeeze(1),
                     embedded.squeeze(1)),
                    dim=1,
                )
            )
            return prediction, hidden.squeeze(0)

    class Seq2Seq(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            attention = Attention()
            self.encoder = Encoder()
            self.decoder = Decoder(attention)

        def forward(self, source, target, teacher_forcing_ratio=0.5):
            batch, target_len = target.shape
            outputs = torch.zeros(
                batch, target_len, tgt_vocab_size, device=source.device
            )

            encoder_outputs, hidden = self.encoder(source)
            # Precompute W_e(encoder_outputs) once instead of once per
            # decoding step: it does not change while the target unrolls.
            encoder_keys = self.decoder.attention.W_e(encoder_outputs)
            mask = (source != PAD).long()

            token = target[:, 0]            # <bos>
            for step in range(1, target_len):
                prediction, hidden = self.decoder(
                    token, hidden, encoder_outputs, encoder_keys, mask
                )
                outputs[:, step] = prediction
                use_teacher = random.random() < teacher_forcing_ratio
                token = (
                    target[:, step] if use_teacher else prediction.argmax(1)
                )

            return outputs

    return Seq2Seq()


def train(splits, epochs: int) -> dict:
    torch, nn = _require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    settings = config.SEQ2SEQ
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_frame, val_frame = splits["train"], splits["val"]

    src_vocab = build_vocabulary(train_frame["body_clean"],
                                 settings["src_vocab_size"])
    tgt_vocab = build_vocabulary(train_frame["headline_clean"],
                                 settings["tgt_vocab_size"])
    print(f"source vocab {len(src_vocab):,} | target vocab {len(tgt_vocab):,}")

    def make_loader(frame, shuffle):
        source = torch.tensor(
            [encode(t, src_vocab, settings["max_src_len"])
             for t in frame["body_clean"]],
            dtype=torch.long,
        )
        target = torch.tensor(
            [encode(t, tgt_vocab, settings["max_tgt_len"], True)
             for t in frame["headline_clean"]],
            dtype=torch.long,
        )
        return DataLoader(TensorDataset(source, target),
                          batch_size=settings["batch_size"], shuffle=shuffle)

    train_loader = make_loader(train_frame, True)
    val_loader = make_loader(val_frame, False)

    model = build_model(len(src_vocab), len(tgt_vocab)).to(device)
    optimiser = torch.optim.Adam(model.parameters(),
                                 lr=settings["learning_rate"])
    criterion = nn.CrossEntropyLoss(ignore_index=PAD)

    history = []
    best_loss = float("inf")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        # Scheduled sampling: lean on the ground truth early, wean off it.
        ratio = settings["teacher_forcing_ratio"] * (1 - (epoch - 1) / epochs)

        model.train()
        running = 0.0
        for source, target in train_loader:
            source, target = source.to(device), target.to(device)
            optimiser.zero_grad()
            outputs = model(source, target, ratio)
            # Drop position 0: it is <bos>, which is given, not predicted.
            loss = criterion(
                outputs[:, 1:].reshape(-1, outputs.size(-1)),
                target[:, 1:].reshape(-1),
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            running += loss.item()

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for source, target in val_loader:
                source, target = source.to(device), target.to(device)
                outputs = model(source, target, 0.0)   # no teacher forcing
                val_loss += criterion(
                    outputs[:, 1:].reshape(-1, outputs.size(-1)),
                    target[:, 1:].reshape(-1),
                ).item()

        entry = {
            "epoch": epoch,
            "teacher_forcing_ratio": round(ratio, 3),
            "train_loss": running / max(1, len(train_loader)),
            "val_loss": val_loss / max(1, len(val_loader)),
        }
        history.append(entry)
        print(
            f"epoch {epoch}  tf {ratio:.2f}  train {entry['train_loss']:.4f} "
            f" val {entry['val_loss']:.4f}"
        )

        if entry["val_loss"] < best_loss:
            best_loss = entry["val_loss"]
            torch.save(model.state_dict(), OUT_DIR / "best_model.pt")

    (OUT_DIR / "src_vocab.json").write_text(json.dumps(src_vocab),
                                            encoding="utf-8")
    (OUT_DIR / "tgt_vocab.json").write_text(json.dumps(tgt_vocab),
                                            encoding="utf-8")
    (OUT_DIR / "config.json").write_text(
        json.dumps({
            "model_type": "custom_seq2seq_attention",
            "emb_dim": settings["emb_dim"],
            "hidden_dim": settings["hidden_dim"],
            "max_src_len": settings["max_src_len"],
            "max_tgt_len": settings["max_tgt_len"],
            "src_vocab_size": len(src_vocab),
            "tgt_vocab_size": len(tgt_vocab),
            "pad_token": PAD, "unk_token": UNK,
            "bos_token": BOS, "eos_token": EOS,
        }, indent=4),
        encoding="utf-8",
    )
    (OUT_DIR / "history.json").write_text(json.dumps(history, indent=2),
                                          encoding="utf-8")

    # The original run never wrote this file -- the notebook cell that was
    # supposed to save it failed, and the loss was only noticed much later.
    # Checking here turns a silent gap into an immediate error.
    checkpoint = OUT_DIR / "best_model.pt"
    if not checkpoint.exists():
        raise RuntimeError(f"training finished but {checkpoint} was not written")

    print(f"Artifacts -> {OUT_DIR}")
    return {"history": history}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=config.SEQ2SEQ["epochs"])
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows))
    train(build_splits(frame), args.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
