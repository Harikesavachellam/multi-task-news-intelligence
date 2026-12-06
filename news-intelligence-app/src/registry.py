"""Model loaders and availability checks.

Everything that touches a model file lives here. Loaders are cached, so a model
is read from disk (or pulled from S3) once per process and then reused across
reruns of the Streamlit script.

The custom architectures are reconstructed from the checkpoints themselves
rather than from the original training code, which was lost. For the BiLSTM
classifier that reconstruction is exact: the tensor shapes in
``classification/bilstm/best_model.pt`` pin down every layer.
"""

from __future__ import annotations

import logging
import re

from . import catalog, paths

log = logging.getLogger(__name__)

WORD_RE = re.compile(r"[A-Za-z0-9']+")
TOKEN_RE = re.compile(r"\w+|[^\w\s]")

PAD_ID = 0
UNK_ID = 1


# --------------------------------------------------------------------------- #
# Caching shim: use Streamlit's resource cache when available, else lru_cache
# --------------------------------------------------------------------------- #
try:  # pragma: no cover - depends on runtime
    import streamlit as _st

    def cache_resource(func):
        return _st.cache_resource(show_spinner=False)(func)

except Exception:  # pragma: no cover
    from functools import lru_cache

    def cache_resource(func):
        return lru_cache(maxsize=None)(func)


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name() -> str:
    try:
        return str(get_device())
    except Exception:  # noqa: BLE001 - torch may not be installed
        return "cpu (torch unavailable)"


# --------------------------------------------------------------------------- #
# Small artifact helpers
# --------------------------------------------------------------------------- #
def tokenize(text: str, lower: bool = True, normalize_digits: bool = False) -> list[str]:
    """Whitespace/punctuation word tokenizer used by the from-scratch models."""
    if lower:
        text = text.lower()
    tokens = WORD_RE.findall(text)
    if normalize_digits:
        tokens = [re.sub(r"\d", "0", tok) for tok in tokens]
    return tokens


def _coerce_vocab(raw) -> dict[str, int]:
    """Accept any of the vocabulary layouts this project produced."""
    if isinstance(raw, list):
        return {word: idx for idx, word in enumerate(raw)}
    if isinstance(raw, dict):
        for key in ("stoi", "word2idx", "word2id", "vocab", "token_to_id"):
            if key in raw and isinstance(raw[key], dict):
                return {str(k): int(v) for k, v in raw[key].items()}
        if raw and all(isinstance(v, int) for v in raw.values()):
            return {str(k): int(v) for k, v in raw.items()}
        if raw and all(isinstance(v, str) for v in raw.values()):
            # id -> word mapping
            return {str(v): int(k) for k, v in raw.items()}
    raise ValueError("Unrecognised vocabulary file layout")


def _coerce_label_map(raw) -> tuple[dict[str, int], dict[int, str]]:
    """Return (label2id, id2label) from any of the label-map layouts used here."""
    if isinstance(raw, dict):
        for key in ("label2id", "label_to_id", "tag2idx", "tag_to_id"):
            if key in raw and isinstance(raw[key], dict):
                raw = raw[key]
                break
        else:
            for key in ("id2label", "id_to_label", "idx2tag"):
                if key in raw and isinstance(raw[key], dict):
                    id2label = {int(k): str(v) for k, v in raw[key].items()}
                    return {v: k for k, v in id2label.items()}, id2label

    if isinstance(raw, list):
        id2label = {idx: str(name) for idx, name in enumerate(raw)}
        return {v: k for k, v in id2label.items()}, id2label

    if isinstance(raw, dict) and raw:
        if all(isinstance(v, int) for v in raw.values()):
            label2id = {str(k): int(v) for k, v in raw.items()}
            return label2id, {v: k for k, v in label2id.items()}
        if all(isinstance(v, str) for v in raw.values()):
            id2label = {int(k): str(v) for k, v in raw.items()}
            return {v: k for k, v in id2label.items()}, id2label

    raise ValueError("Unrecognised label-map file layout")


@cache_resource
def load_label_map(rel_path: str):
    label2id, id2label = _coerce_label_map(paths.load_json(rel_path))
    return label2id, id2label


@cache_resource
def load_vocab(rel_path: str) -> dict[str, int]:
    return _coerce_vocab(paths.load_json(rel_path))


@cache_resource
def load_metrics(rel_path: str):
    try:
        return paths.load_json(rel_path)
    except Exception as exc:  # noqa: BLE001
        log.info("No metrics at %s (%s)", rel_path, exc)
        return None


# --------------------------------------------------------------------------- #
# Availability
# --------------------------------------------------------------------------- #
TORCH_TYPES = ("bilstm_cls", "bilstm_ner", "seq2seq_attention")


def _torch_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("torch") is not None


def availability(entry: dict) -> tuple[bool, str]:
    """(usable, reason) for one catalogue entry.

    Checks the runtime dependency as well as the files. A model whose weights
    are on disk but whose framework is not installed is *not* usable, and saying
    so here lets ``best_available`` fall through to a model that works instead of
    picking one that fails at inference time.
    """
    kind = entry["type"]

    if kind in ("rule_based", "extractive"):
        return True, "Code-only model, no weights required"

    if (kind in TORCH_TYPES or kind.startswith("hf_")) and not _torch_available():
        return False, "PyTorch is not installed in this environment"

    if kind.startswith("hf_"):
        found = paths.first_dir_with_weights(entry.get("dirs", []))
        if found:
            return True, f"Weights found in {found}"
        return False, "No weights file in any candidate directory"

    missing = [rel for rel in entry.get("files", {}).values() if not paths.exists(rel)]
    if missing:
        return False, "Missing: " + ", ".join(sorted(missing))
    return True, "All artifacts present"


def available_models(task: str, family: str) -> list[dict]:
    out = []
    for entry in catalog.CATALOG[task][family]:
        ok, reason = availability(entry)
        out.append({**entry, "available": ok, "reason": reason})
    return out


def inventory() -> list[dict]:
    """Flat availability report for every catalogue entry -- used by the UI panel."""
    rows = []
    for task, family, entry in catalog.iter_specs():
        ok, reason = availability(entry)
        rows.append(
            {
                "Task": catalog.TASK_LABELS[task],
                "Family": family,
                "Model": entry["name"],
                "Features": entry.get("features", ""),
                "Status": "ready" if ok else "unavailable",
                "Detail": reason,
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Classical pipelines
# --------------------------------------------------------------------------- #
@cache_resource
def load_sklearn_pipeline(rel_path: str):
    import joblib

    return joblib.load(paths.resolve(rel_path))


# --------------------------------------------------------------------------- #
# Custom BiLSTM classifier
# --------------------------------------------------------------------------- #
def _build_bilstm_classifier(vocab_size, emb_dim, hidden_dim, num_classes, num_layers, pooling):
    import torch
    from torch import nn

    class BiLSTMClassifier(nn.Module):
        """Reconstructed from the checkpoint's tensor shapes.

        ``fc`` is a 4-element Sequential so that the parameter names are
        ``fc.1.*`` and ``fc.3.*``, matching the saved state dict exactly.
        """

        def __init__(self):
            super().__init__()
            self.pooling = pooling
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
            self.lstm = nn.LSTM(
                emb_dim,
                hidden_dim,
                num_layers=num_layers,
                bidirectional=True,
                batch_first=True,
                dropout=0.3 if num_layers > 1 else 0.0,
            )
            self.fc = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, num_classes),
            )

        def forward(self, ids):
            emb = self.embedding(ids)
            outputs, (hidden, _) = self.lstm(emb)
            if self.pooling == "mean":
                mask = (ids != PAD_ID).unsqueeze(-1).to(outputs.dtype)
                pooled = (outputs * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            else:
                pooled = torch.cat([hidden[-2], hidden[-1]], dim=1)
            return self.fc(pooled)

    return BiLSTMClassifier()


@cache_resource
def load_bilstm_classifier(weights_rel: str, vocab_rel: str, label_rel: str, pooling: str = "last_hidden"):
    """Load the from-scratch BiLSTM classifier, inferring its shape from the checkpoint."""
    import torch

    ckpt = torch.load(paths.resolve(weights_rel), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    if "embedding.weight" not in state:
        raise RuntimeError(
            "Unexpected checkpoint layout. Keys found: " + ", ".join(list(state)[:12])
        )

    vocab_size, emb_dim = state["embedding.weight"].shape
    hidden_dim = state["lstm.weight_ih_l0"].shape[0] // 4
    layer_ids = {
        int(key.split("_l", 1)[1].split("_", 1)[0])
        for key in state
        if key.startswith("lstm.weight_ih_l")
    }
    num_layers = max(layer_ids) + 1

    fc_indices = sorted(
        int(m.group(1)) for m in (re.match(r"fc\.(\d+)\.weight$", k) for k in state) if m
    )
    if fc_indices != [1, 3]:
        raise RuntimeError(
            f"Unexpected classifier head layout (fc indices {fc_indices}). "
            "Adjust _build_bilstm_classifier to match."
        )
    num_classes = state["fc.3.weight"].shape[0]

    model = _build_bilstm_classifier(
        vocab_size, emb_dim, hidden_dim, num_classes, num_layers, pooling
    )
    model.load_state_dict(state, strict=True)
    model.to(get_device()).eval()

    _, id2label = load_label_map(label_rel)
    return {
        "model": model,
        "vocab": load_vocab(vocab_rel),
        "id2label": id2label,
        "device": get_device(),
        "arch": {
            "vocab_size": int(vocab_size),
            "emb_dim": int(emb_dim),
            "hidden_dim": int(hidden_dim),
            "num_layers": int(num_layers),
            "num_classes": int(num_classes),
            "pooling": pooling,
        },
        "trained_epochs": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "best_val_loss": ckpt.get("best_val_loss") if isinstance(ckpt, dict) else None,
    }


# --------------------------------------------------------------------------- #
# Custom BiLSTM token tagger (NER)
# --------------------------------------------------------------------------- #
def _build_bilstm_tagger(vocab_size, emb_dim, hidden_dim, num_tags):
    from torch import nn

    class BiLSTMTagger(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD_ID)
            self.lstm = nn.LSTM(
                emb_dim, hidden_dim, bidirectional=True, batch_first=True
            )
            self.fc = nn.Linear(hidden_dim * 2, num_tags)

        def forward(self, ids):
            outputs, _ = self.lstm(self.embedding(ids))
            return self.fc(outputs)

    return BiLSTMTagger()


@cache_resource
def load_bilstm_tagger(weights_rel: str, vocab_rel: str, config_rel: str, label_rel: str):
    """Load the from-scratch BiLSTM NER tagger.

    The original training code is gone and no checkpoint survives, so the layer
    names here are the project's usual convention. If a retrained checkpoint
    uses different names the error message lists the keys it actually contains.
    """
    import torch

    cfg = paths.load_json(config_rel)
    ckpt = torch.load(paths.resolve(weights_rel), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt

    model = _build_bilstm_tagger(
        cfg.get("vocab_size"),
        cfg.get("embedding_dim", 128),
        cfg.get("hidden_dim", 128),
        cfg.get("num_tags"),
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(
            "Tagger checkpoint does not match the expected architecture.\n"
            f"Missing: {list(missing)[:8]}\nUnexpected: {list(unexpected)[:8]}"
        )
    model.to(get_device()).eval()

    _, id2label = load_label_map(label_rel)
    return {
        "model": model,
        "vocab": load_vocab(vocab_rel),
        "id2label": id2label,
        "config": cfg,
        "device": get_device(),
    }


# --------------------------------------------------------------------------- #
# Hugging Face models
# --------------------------------------------------------------------------- #
def _hf_dirs(entry: dict) -> tuple[str, str]:
    """(weights_dir, tokenizer_dir) as relative artifact paths."""
    weights_rel = paths.first_dir_with_weights(entry.get("dirs", []))
    if weights_rel is None:
        raise FileNotFoundError(
            "No weights file found in any of: " + ", ".join(entry.get("dirs", []))
        )
    tokenizer_rel = weights_rel
    if not paths.exists(f"{weights_rel}/tokenizer.json") and not paths.exists(
        f"{weights_rel}/vocab.txt"
    ):
        for candidate in entry.get("dirs", []):
            if paths.exists(f"{candidate}/tokenizer.json") or paths.exists(
                f"{candidate}/vocab.txt"
            ):
                tokenizer_rel = candidate
                break
    return weights_rel, tokenizer_rel


@cache_resource
def load_hf_classifier(weights_rel: str, tokenizer_rel: str, label_rel: str | None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(paths.resolve_dir(tokenizer_rel))
    model = AutoModelForSequenceClassification.from_pretrained(paths.resolve_dir(weights_rel))
    model.to(get_device()).eval()

    id2label = None
    if label_rel:
        _, id2label = load_label_map(label_rel)
    if not id2label:
        id2label = {int(k): str(v) for k, v in (model.config.id2label or {}).items()}
    return {"model": model, "tokenizer": tok, "id2label": id2label, "device": get_device()}


@cache_resource
def load_hf_tagger(weights_rel: str, tokenizer_rel: str, label_rel: str | None):
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(paths.resolve_dir(tokenizer_rel))
    model = AutoModelForTokenClassification.from_pretrained(paths.resolve_dir(weights_rel))
    model.to(get_device()).eval()

    id2label = None
    if label_rel:
        _, id2label = load_label_map(label_rel)
    if not id2label:
        id2label = {int(k): str(v) for k, v in (model.config.id2label or {}).items()}
    return {"model": model, "tokenizer": tok, "id2label": id2label, "device": get_device()}


@cache_resource
def load_hf_summarizer(weights_rel: str, tokenizer_rel: str):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(paths.resolve_dir(tokenizer_rel))
    model = AutoModelForSeq2SeqLM.from_pretrained(paths.resolve_dir(weights_rel))
    model.to(get_device()).eval()
    return {"model": model, "tokenizer": tok, "device": get_device()}


# --------------------------------------------------------------------------- #
# Custom GRU sequence-to-sequence summarizer with attention
# --------------------------------------------------------------------------- #
def _build_seq2seq(cfg):
    import torch
    from torch import nn

    pad_idx = cfg.get("pad_token", PAD_ID)

    class Encoder(nn.Module):
        def __init__(self, vocab_size, emb_dim, hidden_dim):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
            self.gru = nn.GRU(emb_dim, hidden_dim, bidirectional=True, batch_first=True)
            self.fc = nn.Linear(hidden_dim * 2, hidden_dim)

        def forward(self, ids):
            outputs, hidden = self.gru(self.embedding(ids))
            hidden = torch.tanh(
                self.fc(torch.cat((hidden[-2], hidden[-1]), dim=1))
            )
            return outputs, hidden

    class Attention(nn.Module):
        def __init__(self, hidden_dim):
            super().__init__()
            self.W_h = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.W_e = nn.Linear(hidden_dim * 2, hidden_dim, bias=True)
            self.v = nn.Linear(hidden_dim, 1, bias=False)

        def forward(self, hidden, encoder_keys, mask):
            energy = torch.tanh(self.W_h(hidden).unsqueeze(1) + encoder_keys)
            scores = self.v(energy).squeeze(2)
            scores = scores.masked_fill(mask == 0, torch.finfo(energy.dtype).min)
            return torch.softmax(scores, dim=1)

    class Decoder(nn.Module):
        def __init__(self, vocab_size, emb_dim, hidden_dim, attention):
            super().__init__()
            self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
            self.attention = attention
            self.gru = nn.GRU((hidden_dim * 2) + emb_dim, hidden_dim, batch_first=True)
            self.fc_out = nn.Linear((hidden_dim * 3) + emb_dim, vocab_size)

        def forward(self, token, hidden, encoder_outputs, encoder_keys, mask):
            embedded = self.embedding(token.unsqueeze(1))
            weights = self.attention(hidden, encoder_keys, mask).unsqueeze(1)
            weighted = torch.bmm(weights, encoder_outputs)
            output, hidden = self.gru(
                torch.cat((embedded, weighted), dim=2), hidden.unsqueeze(0)
            )
            prediction = self.fc_out(
                torch.cat(
                    (output.squeeze(1), weighted.squeeze(1), embedded.squeeze(1)), dim=1
                )
            )
            return prediction, hidden.squeeze(0)

    class Seq2Seq(nn.Module):
        def __init__(self):
            super().__init__()
            attention = Attention(cfg["hidden_dim"])
            self.encoder = Encoder(cfg["src_vocab_size"], cfg["emb_dim"], cfg["hidden_dim"])
            self.decoder = Decoder(
                cfg["tgt_vocab_size"], cfg["emb_dim"], cfg["hidden_dim"], attention
            )

    return Seq2Seq()


@cache_resource
def load_seq2seq_summarizer(weights_rel: str, config_rel: str, src_vocab_rel: str, tgt_vocab_rel: str):
    import torch

    cfg = paths.load_json(config_rel)
    model = _build_seq2seq(cfg)

    ckpt = torch.load(paths.resolve(weights_rel), map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    model.load_state_dict(state)
    model.to(get_device()).eval()

    src_vocab = _coerce_vocab(paths.load_json(src_vocab_rel))
    tgt_vocab = _coerce_vocab(paths.load_json(tgt_vocab_rel))
    return {
        "model": model,
        "cfg": cfg,
        "src_vocab": src_vocab,
        "id2word": {idx: word for word, idx in tgt_vocab.items()},
        "device": get_device(),
    }


# --------------------------------------------------------------------------- #
# Extractive summarizer module
# --------------------------------------------------------------------------- #
@cache_resource
def load_extractive():
    from . import extractive

    return extractive


def extractive_config(entry: dict) -> dict:
    defaults = {"top_k_sentences": 2, "max_words": 75}
    rel = entry.get("config")
    if not rel:
        return defaults
    try:
        return {**defaults, **paths.load_json(rel)}
    except Exception:  # noqa: BLE001
        return defaults


__all__ = [
    "availability",
    "available_models",
    "device_name",
    "extractive_config",
    "inventory",
    "load_bilstm_classifier",
    "load_bilstm_tagger",
    "load_extractive",
    "load_hf_classifier",
    "load_hf_summarizer",
    "load_hf_tagger",
    "load_label_map",
    "load_metrics",
    "load_seq2seq_summarizer",
    "load_sklearn_pipeline",
    "tokenize",
]
