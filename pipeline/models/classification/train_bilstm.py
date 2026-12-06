"""From-scratch BiLSTM classifier (spec section 4.1 [2]).

The architecture here is not a guess. It was recovered from the tensor
shapes inside ``artifacts/classification/bilstm/best_model.pt``:

    embedding.weight            (223470, 128)   -> vocab 223,470, dim 128
    lstm.weight_ih_l0           (512, 128)      -> hidden 128 (4 gates x 128)
    lstm.weight_ih_l0_reverse   present         -> bidirectional
    lstm.weight_ih_l1           present         -> 2 layers
    fc.1.weight                 (128, 256)      -> 256 = 2 x 128, both
                                                   directions concatenated
    fc.3.weight                 (16, 128)       -> 16 classes

``fc`` being indexed 1 and 3 rather than 0 and 2 is what tells you the head
is a ``Sequential`` whose slots 0 and 2 hold modules with no parameters --
a Dropout and a ReLU. ``build_model`` below reproduces that exactly, which
is why the saved checkpoint loads into it with ``strict=True``.

Why BiLSTM and not a CNN: a news category is often decided by a handful of
words scattered through a long article, and an LSTM reading in both
directions can carry that evidence to the final state from either end. A CNN
with a fixed window would have to see those words close together.

Run it:

    python -m pipeline.models.classification.train_bilstm --nrows 20000
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from pipeline import config
from pipeline.data.cleaning import simple_tokenise
from pipeline.data.dataset import build_splits, clean_frame, load_raw

OUT_DIR = config.OUTPUT_DIR / "models" / "classification" / "bilstm"

PAD, UNK = "<pad>", "<unk>"
PAD_ID, UNK_ID = 0, 1

_TORCH_HINT = (
    "This script needs PyTorch. On a CPU-only machine install the CPU wheel, "
    "which avoids a ~2 GB CUDA download:\n"
    "  pip install torch --index-url https://download.pytorch.org/whl/cpu"
)


def _require_torch():
    """Import torch lazily so the module stays readable without it."""
    try:
        import torch
        from torch import nn
    except ImportError as exc:                       # pragma: no cover
        raise ImportError(_TORCH_HINT) from exc
    return torch, nn


# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

def build_vocabulary(
    texts, min_freq: int = config.BILSTM_CLS["min_freq"]
) -> dict[str, int]:
    """Map tokens to ids, reserving 0 for <pad> and 1 for <unk>.

    Built from the training split only. Including validation or test text
    would let the model allocate an embedding for a word it is supposed to
    be meeting for the first time at evaluation.
    """
    counter: Counter = Counter()
    for text in texts:
        counter.update(simple_tokenise(text))

    vocabulary = {PAD: PAD_ID, UNK: UNK_ID}
    for token, count in counter.most_common():
        if count < min_freq:
            break                       # most_common is sorted, so stop here
        vocabulary[token] = len(vocabulary)

    return vocabulary


def encode(text: str, vocabulary: dict[str, int], max_len: int) -> list[int]:
    """Tokens -> fixed-length id sequence, padded or truncated."""
    ids = [
        vocabulary.get(token, UNK_ID)
        for token in simple_tokenise(text)[:max_len]
    ]
    return ids + [PAD_ID] * (max_len - len(ids))


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------

def build_model(
    vocab_size: int,
    num_classes: int,
    embedding_dim: int = config.BILSTM_CLS["embedding_dim"],
    hidden_dim: int = config.BILSTM_CLS["hidden_dim"],
    num_layers: int = config.BILSTM_CLS["num_layers"],
    dropout: float = config.BILSTM_CLS["dropout"],
    pretrained_embeddings=None,
):
    """Build the classifier, matching the saved checkpoint's module names.

    ``pretrained_embeddings`` accepts a Word2Vec matrix, which is the hook
    the specification asks for ("use pretrained Word2Vec/GloVe or train
    embeddings from scratch"). Passing None trains the embedding table from
    scratch, which is what the saved checkpoint did.
    """
    torch, nn = _require_torch()

    class BiLSTMClassifier(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(
                vocab_size, embedding_dim, padding_idx=PAD_ID
            )
            if pretrained_embeddings is not None:
                self.embedding.weight.data.copy_(
                    torch.as_tensor(pretrained_embeddings)
                )

            self.lstm = nn.LSTM(
                embedding_dim,
                hidden_dim,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                # Inter-layer dropout only applies with >1 layer; passing a
                # non-zero value on a 1-layer LSTM makes PyTorch warn.
                dropout=dropout if num_layers > 1 else 0.0,
            )

            # Slots 0 and 2 hold parameterless modules. That is what puts the
            # two Linear layers at indices 1 and 3 in the state dict.
            self.fc = nn.Sequential(
                nn.Dropout(dropout),                      # 0
                nn.Linear(hidden_dim * 2, hidden_dim),    # 1
                nn.ReLU(),                                # 2
                nn.Linear(hidden_dim, num_classes),       # 3
            )

        def forward(self, input_ids):
            embedded = self.embedding(input_ids)
            _, (hidden, _) = self.lstm(embedded)

            # hidden is (num_layers * 2, batch, hidden). Take the last
            # layer's forward and backward states and concatenate them, so
            # the head sees evidence gathered from both ends of the article.
            forward_state, backward_state = hidden[-2], hidden[-1]
            pooled = torch.cat((forward_state, backward_state), dim=1)
            return self.fc(pooled)

    return BiLSTMClassifier()


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------

def train(
    splits,
    epochs: int = config.BILSTM_CLS["epochs"],
    batch_size: int = config.BILSTM_CLS["batch_size"],
    learning_rate: float = config.BILSTM_CLS["learning_rate"],
    max_len: int = config.BILSTM_CLS["max_len"],
    patience: int = 2,
) -> dict:
    """Train with early stopping on validation loss."""
    torch, nn = _require_torch()
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    train_frame, val_frame = splits["train"], splits["val"]

    vocabulary = build_vocabulary(train_frame["body_clean"])
    labels = sorted(train_frame["category"].unique())
    label_map = {label: index for index, label in enumerate(labels)}
    print(f"vocabulary {len(vocabulary):,} | classes {len(labels)}")

    def make_loader(frame, shuffle: bool):
        x = torch.tensor(
            [encode(t, vocabulary, max_len) for t in frame["body_clean"]],
            dtype=torch.long,
        )
        y = torch.tensor(
            [label_map[c] for c in frame["category"]], dtype=torch.long
        )
        return DataLoader(TensorDataset(x, y), batch_size=batch_size,
                          shuffle=shuffle)

    train_loader = make_loader(train_frame, True)
    val_loader = make_loader(val_frame, False)

    model = build_model(len(vocabulary), len(labels)).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Class weights counteract the imbalance the EDA found: without them the
    # model can score well simply by predicting 'news' and 'sports'.
    counts = Counter(train_frame["category"])
    weights = torch.tensor(
        [len(train_frame) / (len(labels) * counts[c]) for c in labels],
        dtype=torch.float,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    history: list[dict] = []
    best_loss, bad_epochs = float("inf"), 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimiser.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            # News articles are long; without clipping the gradient through
            # 300 timesteps can explode and wipe out the run.
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimiser.step()
            running += loss.item() * inputs.size(0)

        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                logits = model(inputs)
                val_loss += criterion(logits, targets).item() * inputs.size(0)
                correct += (logits.argmax(1) == targets).sum().item()
                total += targets.size(0)

        entry = {
            "epoch": epoch,
            "train_loss": running / len(train_loader.dataset),
            "val_loss": val_loss / total,
            "val_accuracy": correct / total,
        }
        history.append(entry)
        print(
            f"epoch {epoch}  train {entry['train_loss']:.4f}  "
            f"val {entry['val_loss']:.4f}  acc {entry['val_accuracy']:.4f}"
        )

        if entry["val_loss"] < best_loss:
            best_loss, bad_epochs = entry["val_loss"], 0
            # Saving the optimiser state as well is what makes the saved
            # checkpoint resumable rather than inference-only.
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimiser.state_dict(),
                    "epoch": epoch,
                    "best_val_loss": best_loss,
                },
                OUT_DIR / "best_model.pt",
            )
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"early stopping after epoch {epoch}")
                break

    (OUT_DIR / "vocab.json").write_text(
        json.dumps(vocabulary), encoding="utf-8"
    )
    (OUT_DIR / "label_map.json").write_text(
        json.dumps(label_map, indent=4), encoding="utf-8"
    )
    (OUT_DIR / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    _plot_curves(history)

    print(f"\nArtifacts -> {OUT_DIR}")
    return {"history": history, "vocab_size": len(vocabulary)}


def _plot_curves(history: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [h["train_loss"] for h in history], label="train")
    axes[0].plot(epochs, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss")
    axes[0].legend()
    axes[1].plot(epochs, [h["val_accuracy"] for h in history])
    axes[1].set_title("Validation accuracy")
    for axis in axes:
        axis.set_xlabel("epoch")
    figure.savefig(OUT_DIR / "learning_curves.png", bbox_inches="tight",
                   dpi=120)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrows", type=int, default=None)
    parser.add_argument("--epochs", type=int,
                        default=config.BILSTM_CLS["epochs"])
    parser.add_argument("--csv", default=None)
    args = parser.parse_args(argv)

    frame, _ = clean_frame(load_raw(args.csv, nrows=args.nrows))
    splits = build_splits(frame)
    train(splits, epochs=args.epochs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
