"""Task dispatch -- one stable contract per task, whatever model is behind it.

The UI never touches a model directly. It calls ``run()`` with a task, a model
family and a catalogue entry, and gets back a dictionary with the same shape no
matter which of the nine models served the request. That is what makes the model
selector in the sidebar meaningful: swapping families changes the engine, not
the output format.

Contracts
---------
classification -> {"label", "confidence", "scores": {label: prob}}
ner            -> {"entities": [{"start", "end", "text", "label"}], "counts": {...}}
summarization  -> {"summary", "sentences"}

Every call is timed and logged to RDS (or the SQLite fallback) via ``db``.
"""

from __future__ import annotations

import logging
import re
import time

from . import business, catalog, db, registry

log = logging.getLogger(__name__)

WORD_RE = re.compile(r"[A-Za-z0-9']+")

DEFAULT_OPTIONS = {
    "max_len": 256,
    "pooling": "last_hidden",
    "top_k_sentences": 2,
    "max_words": 75,
    "num_beams": 4,
    "max_summary_tokens": 48,
    "ner_max_tokens": 512,
}


def tokenize_with_offsets(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    tokens, offsets = [], []
    for match in WORD_RE.finditer(text):
        tokens.append(match.group(0))
        offsets.append((match.start(), match.end()))
    return tokens, offsets


def _bio_to_spans(tokens, offsets, tags, text) -> list[dict]:
    """Merge BIO token tags into character spans."""
    spans: list[dict] = []
    current = None
    for token_idx, tag in enumerate(tags):
        if token_idx >= len(offsets):
            break
        start, end = offsets[token_idx]
        if tag in ("O", "PAD", "<PAD>", "") or tag is None:
            current = None
            continue
        prefix, _, label = tag.partition("-")
        if not label:
            prefix, label = "B", tag
        if prefix == "B" or current is None or current["label"] != label:
            current = {"start": start, "end": end, "label": label}
            spans.append(current)
        else:
            current["end"] = end
    for span in spans:
        span["text"] = text[span["start"] : span["end"]]
    return [s for s in spans if s["text"].strip()]


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def predict_classification(text: str, entry: dict, options: dict) -> dict:
    kind = entry["type"]

    if kind == "sklearn":
        pipeline = registry.load_sklearn_pipeline(entry["files"]["pipeline"])
        classes = list(getattr(pipeline, "classes_", []))
        probabilities = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba([text])[0]
        else:  # LinearSVC and friends expose decision_function only
            scores = pipeline.decision_function([text])[0]
            exp = [pow(2.718281828, float(s)) for s in scores]
            total = sum(exp) or 1.0
            probabilities = [value / total for value in exp]

        names = classes
        if classes and isinstance(classes[0], (int, float)):
            _, id2label = registry.load_label_map(entry["label_map"])
            names = [id2label.get(int(c), str(c)) for c in classes]

        scores_map = {str(n): float(p) for n, p in zip(names, probabilities)}
        best = max(scores_map, key=scores_map.get)
        return {"label": best, "confidence": scores_map[best], "scores": scores_map}

    if kind == "bilstm_cls":
        import torch

        bundle = registry.load_bilstm_classifier(
            entry["files"]["weights"],
            entry["files"]["vocab"],
            entry["label_map"],
            options.get("pooling", "last_hidden"),
        )
        vocab = bundle["vocab"]
        tokens = registry.tokenize(text)[: options.get("max_len", 256)] or ["<unk>"]
        ids = [vocab.get(tok, registry.UNK_ID) for tok in tokens]
        tensor = torch.tensor([ids], dtype=torch.long, device=bundle["device"])
        with torch.no_grad():
            logits = bundle["model"](tensor)
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
        id2label = bundle["id2label"]
        scores_map = {
            str(id2label.get(i, i)): float(p) for i, p in enumerate(probabilities)
        }
        best = max(scores_map, key=scores_map.get)
        return {"label": best, "confidence": scores_map[best], "scores": scores_map}

    if kind == "hf_seqcls":
        import torch

        weights_rel, tokenizer_rel = registry._hf_dirs(entry)
        bundle = registry.load_hf_classifier(
            weights_rel, tokenizer_rel, entry.get("label_map")
        )
        inputs = bundle["tokenizer"](
            text,
            truncation=True,
            max_length=options.get("max_len", 256),
            return_tensors="pt",
        ).to(bundle["device"])
        with torch.no_grad():
            logits = bundle["model"](**inputs).logits
            probabilities = torch.softmax(logits, dim=1)[0].cpu().tolist()
        id2label = bundle["id2label"]
        scores_map = {
            str(id2label.get(i, f"LABEL_{i}")): float(p)
            for i, p in enumerate(probabilities)
        }
        best = max(scores_map, key=scores_map.get)
        return {"label": best, "confidence": scores_map[best], "scores": scores_map}

    raise ValueError(f"Unsupported classification model type: {kind}")


# --------------------------------------------------------------------------- #
# Named entity recognition
# --------------------------------------------------------------------------- #
def predict_ner(text: str, entry: dict, options: dict) -> dict:
    kind = entry["type"]

    if kind == "rule_based":
        from . import rules_ner

        entities = rules_ner.extract(text)

    elif kind == "bilstm_ner":
        import torch

        bundle = registry.load_bilstm_tagger(
            entry["files"]["weights"],
            entry["files"]["vocab"],
            entry["files"]["config"],
            entry["label_map"],
        )
        cfg = bundle["config"]
        limit = cfg.get("max_len", options.get("ner_max_tokens", 512))
        tokens, offsets = tokenize_with_offsets(text)
        tokens, offsets = tokens[:limit], offsets[:limit]
        lookup = [
            registry.tokenize(tok, normalize_digits=cfg.get("normalize_digits", False))
            for tok in tokens
        ]
        flat = [parts[0] if parts else tok.lower() for parts, tok in zip(lookup, tokens)]
        ids = [bundle["vocab"].get(tok, cfg.get("unk_word_id", 1)) for tok in flat]
        if not ids:
            return {"entities": [], "counts": {}}
        tensor = torch.tensor([ids], dtype=torch.long, device=bundle["device"])
        with torch.no_grad():
            logits = bundle["model"](tensor)
            predicted = logits.argmax(dim=-1)[0].cpu().tolist()
        tags = [bundle["id2label"].get(int(p), "O") for p in predicted]
        entities = _bio_to_spans(tokens, offsets, tags, text)

    elif kind == "hf_tokcls":
        import torch

        weights_rel, tokenizer_rel = registry._hf_dirs(entry)
        bundle = registry.load_hf_tagger(
            weights_rel, tokenizer_rel, entry.get("label_map")
        )
        encoded = bundle["tokenizer"](
            text,
            truncation=True,
            max_length=options.get("max_len", 128),
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        encoded = {k: v.to(bundle["device"]) for k, v in encoded.items()}
        with torch.no_grad():
            logits = bundle["model"](**encoded).logits
            predicted = logits.argmax(dim=-1)[0].cpu().tolist()

        tokens, offsets, tags = [], [], []
        for (start, end), pred in zip(offset_mapping, predicted):
            if start == end:  # special token
                continue
            tokens.append(text[start:end])
            offsets.append((start, end))
            tags.append(bundle["id2label"].get(int(pred), "O"))
        entities = _bio_to_spans(tokens, offsets, tags, text)

    else:
        raise ValueError(f"Unsupported NER model type: {kind}")

    counts: dict[str, int] = {}
    for ent in entities:
        counts[ent["label"]] = counts.get(ent["label"], 0) + 1
    return {"entities": entities, "counts": dict(sorted(counts.items()))}


# --------------------------------------------------------------------------- #
# Summarization
# --------------------------------------------------------------------------- #
def predict_summary(text: str, entry: dict, options: dict) -> dict:
    kind = entry["type"]

    if kind == "extractive":
        module = registry.load_extractive()
        config = registry.extractive_config(entry)
        summary = module.generate_summary(
            text,
            top_k=int(options.get("top_k_sentences", config["top_k_sentences"])),
            max_words=int(options.get("max_words", config["max_words"])),
        )
        return {"summary": summary, "sentences": module.top_sentences(text, top_k=3)}

    if kind == "seq2seq_attention":
        import torch

        bundle = registry.load_seq2seq_summarizer(
            entry["files"]["weights"],
            entry["files"]["config"],
            entry["files"]["src_vocab"],
            entry["files"]["tgt_vocab"],
        )
        cfg, model, device = bundle["cfg"], bundle["model"], bundle["device"]
        pad_id = cfg.get("pad_token", 0)
        unk_id = cfg.get("unk_token", 1)
        bos_id = cfg.get("bos_token", 2)
        eos_id = cfg.get("eos_token", 3)

        tokens = WORD_RE.findall(text.lower())[: cfg.get("max_src_len", 200)]
        ids = [bundle["src_vocab"].get(tok, unk_id) for tok in tokens] + [eos_id]
        source = torch.tensor([ids], dtype=torch.long, device=device)
        mask = source != pad_id

        words: list[str] = []
        with torch.no_grad():
            encoder_outputs, hidden = model.encoder(source)
            encoder_keys = model.decoder.attention.W_e(encoder_outputs)
            token = torch.tensor([bos_id], dtype=torch.long, device=device)
            for _ in range(cfg.get("max_tgt_len", 45)):
                prediction, hidden = model.decoder(
                    token, hidden, encoder_outputs, encoder_keys, mask
                )
                top = int(prediction.argmax(dim=1).item())
                if top == eos_id:
                    break
                if top not in (pad_id, bos_id):
                    words.append(bundle["id2word"].get(top, "<unk>"))
                token = torch.tensor([top], dtype=torch.long, device=device)

        summary = re.sub(r"\s+([?.!,;:'])", r"\1", " ".join(words)).strip()
        return {
            "summary": summary or "Model produced no output for this input.",
            "sentences": [],
        }

    if kind == "hf_seq2seq":
        import torch

        weights_rel, tokenizer_rel = registry._hf_dirs(entry)
        bundle = registry.load_hf_summarizer(weights_rel, tokenizer_rel)
        prompt = entry.get("prefix", "") + text
        inputs = bundle["tokenizer"](
            prompt, truncation=True, max_length=512, return_tensors="pt"
        ).to(bundle["device"])
        with torch.no_grad():
            generated = bundle["model"].generate(
                **inputs,
                max_new_tokens=int(options.get("max_summary_tokens", 48)),
                num_beams=int(options.get("num_beams", 4)),
                no_repeat_ngram_size=3,
                early_stopping=True,
            )
        summary = bundle["tokenizer"].decode(generated[0], skip_special_tokens=True)
        return {"summary": summary, "sentences": []}

    raise ValueError(f"Unsupported summarization model type: {kind}")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
PREDICTORS = {
    catalog.CLASSIFICATION: predict_classification,
    catalog.NER: predict_ner,
    catalog.SUMMARIZATION: predict_summary,
}


def run(
    task: str,
    family: str,
    entry: dict,
    text: str,
    options: dict | None = None,
    username: str = "anonymous",
    use_case: str | None = None,
    log_result: bool = True,
) -> dict:
    """Run one task with one model, time it, log it, and return a uniform result."""
    options = {**DEFAULT_OPTIONS, **(options or {})}
    started = time.perf_counter()
    payload: dict = {}
    error = None

    try:
        payload = PREDICTORS[task](text, entry, options)
    except Exception as exc:  # noqa: BLE001 - surfaced to the UI and the log
        error = exc
        log.exception("Inference failed for %s/%s/%s", task, family, entry["key"])

    latency_ms = (time.perf_counter() - started) * 1000.0

    result = {
        "task": task,
        "family": family,
        "model_key": entry["key"],
        "model_name": entry["name"],
        "features": entry.get("features"),
        "latency_ms": latency_ms,
        "error": str(error) if error else None,
        **payload,
    }

    insight = None
    if use_case and not error:
        insight = business.analyse(
            use_case,
            text,
            category=result.get("label"),
            confidence=result.get("confidence"),
            entities=result.get("entities"),
            summary=result.get("summary"),
        )
        result["business"] = insight

    if log_result:
        db.log_inference(
            username=username,
            task_type=task,
            model_family=family,
            model_name=entry["name"],
            input_chars=len(text),
            input_tokens=len(WORD_RE.findall(text)),
            predicted_label=result.get("label"),
            confidence=result.get("confidence"),
            entity_count=len(result.get("entities", []) or []) or None,
            summary_length=len(result.get("summary", "") or "") or None,
            latency_ms=latency_ms,
            error_flag=bool(error),
            error_message=str(error) if error else None,
            business_use_case=use_case,
            business_label=insight["business_label"] if insight else None,
            business_severity=insight["severity"] if insight else None,
        )

    return result


def run_intelligence_report(
    text: str,
    selections: dict[str, tuple[str, dict]],
    options: dict | None = None,
    username: str = "anonymous",
    use_case: str | None = None,
) -> dict:
    """Run all three tasks and fold them into a single business briefing."""
    outputs = {}
    for task, (family, entry) in selections.items():
        outputs[task] = run(
            task, family, entry, text, options, username, use_case=None
        )

    classification = outputs.get(catalog.CLASSIFICATION, {})
    ner = outputs.get(catalog.NER, {})
    summarization = outputs.get(catalog.SUMMARIZATION, {})

    insight = None
    if use_case:
        insight = business.analyse(
            use_case,
            text,
            category=classification.get("label"),
            confidence=classification.get("confidence"),
            entities=ner.get("entities"),
            summary=summarization.get("summary"),
        )
        db.log_inference(
            username=username,
            task_type="intelligence_report",
            model_family="multi",
            model_name="all three tasks",
            input_chars=len(text),
            input_tokens=len(WORD_RE.findall(text)),
            predicted_label=classification.get("label"),
            confidence=classification.get("confidence"),
            entity_count=len(ner.get("entities", []) or []) or None,
            summary_length=len(summarization.get("summary", "") or "") or None,
            latency_ms=sum(o.get("latency_ms", 0.0) for o in outputs.values()),
            error_flag=any(o.get("error") for o in outputs.values()),
            error_message=next((o["error"] for o in outputs.values() if o.get("error")), None),
            business_use_case=use_case,
            business_label=insight["business_label"] if insight else None,
            business_severity=insight["severity"] if insight else None,
        )

    return {"outputs": outputs, "business": insight}
