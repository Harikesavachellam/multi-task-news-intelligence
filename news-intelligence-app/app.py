"""Multi-Task News Intelligence System -- unified Streamlit application.

One interface over three tasks and three model families, plus a business lens
that reads the combined output the way each of the specification's six use cases
needs it.

Run locally:
    streamlit run app.py

Environment (all optional -- the app degrades gracefully without them):
    ARTIFACT_ROOT   local model directory              (default: ./artifacts)
    S3_BUCKET       pull artifacts from S3 instead     (spec 7.2)
    DB_URL          log inferences to RDS              (spec 7.1)
"""

from __future__ import annotations

import html
import io
import os

import pandas as pd
import streamlit as st

from src import business, catalog, contracts, db, paths, registry

st.set_page_config(
    page_title="News Intelligence System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

TASK_CHOICES = {
    "Classification": catalog.CLASSIFICATION,
    "Named Entity Recognition": catalog.NER,
    "Summarization": catalog.SUMMARIZATION,
}
REPORT_CHOICE = "Intelligence Report (all three)"

ENTITY_COLOURS = {
    "PERSON": "#1f6feb",
    "ORG": "#8250df",
    "GPE": "#0f766e",
    "LOC": "#0f766e",
    "NORP": "#9a6700",
    "DATE": "#bf3989",
    "TIME": "#bf3989",
    "MONEY": "#1a7f37",
    "PERCENT": "#1a7f37",
    "QUANTITY": "#656d76",
    "CARDINAL": "#656d76",
    "ORDINAL": "#656d76",
    "PRODUCT": "#a40e26",
    "EVENT": "#953800",
    "FAC": "#6e7781",
    "LAW": "#4c1d95",
    "WORK_OF_ART": "#7d4e00",
    "LANGUAGE": "#656d76",
}

SAMPLE_ARTICLE = (
    "Reuters reported on Tuesday that Northwind Technologies Inc will acquire "
    "Halcyon Labs for $2.4 billion, the largest deal in the sector since 2019. "
    "Chief Executive Maria Delgado said the merger would close in the third "
    "quarter and would not lead to layoffs in Dublin or Singapore. The European "
    "Commission has already opened an antitrust review, and regulators in India "
    "signalled they may follow. Shares of Northwind rose 8.5 percent in London "
    "trading, while Halcyon investors were offered a 12 percent premium. "
    "Analysts at Clearwater Capital warned that the combined company would face "
    "a mandatory data-protection audit under rules taking effect on 1 January "
    "2026."
)


# --------------------------------------------------------------------------- #
# Rendering helpers
# --------------------------------------------------------------------------- #
def severity_badge(insight: dict) -> str:
    colour = insight["severity_colour"]
    return (
        f"<span style='background:{colour};color:#fff;padding:3px 10px;"
        f"border-radius:12px;font-size:0.78rem;font-weight:600;"
        f"letter-spacing:0.04em'>{insight['severity'].upper()}</span>"
    )


def highlight_entities(text: str, entities: list[dict]) -> str:
    """Inline HTML with every entity span wrapped in a coloured chip."""
    if not entities:
        return f"<div style='line-height:1.9'>{html.escape(text)}</div>"

    pieces, cursor = [], 0
    for ent in sorted(entities, key=lambda e: e["start"]):
        if ent["start"] < cursor:
            continue
        pieces.append(html.escape(text[cursor : ent["start"]]))
        colour = ENTITY_COLOURS.get(ent["label"], "#656d76")
        pieces.append(
            f"<span style='background:{colour}1f;border-bottom:2px solid {colour};"
            f"padding:1px 3px;border-radius:3px'>{html.escape(ent['text'])}"
            f"<span style='font-size:0.66rem;color:{colour};font-weight:700;"
            f"margin-left:4px;vertical-align:super'>{ent['label']}</span></span>"
        )
        cursor = ent["end"]
    pieces.append(html.escape(text[cursor:]))
    return (
        "<div style='line-height:2.1;font-size:0.95rem;max-height:420px;"
        "overflow-y:auto;padding:4px'>" + "".join(pieces) + "</div>"
    )


def render_classification(result: dict) -> None:
    if result.get("error"):
        st.error(result["error"])
        return

    left, right = st.columns([1, 2])
    with left:
        st.metric("Predicted category", result["label"])
        st.metric("Confidence", f"{result['confidence']:.1%}")
        st.caption(f"{result['model_name']} · {result['latency_ms']:.0f} ms")
    with right:
        scores = result["scores"]
        top = dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:8])
        st.caption("Confidence across categories (top 8)")
        st.bar_chart(pd.DataFrame({"confidence": top}), height=240)

    with st.expander("All class probabilities"):
        frame = pd.DataFrame(
            sorted(result["scores"].items(), key=lambda kv: kv[1], reverse=True),
            columns=["category", "probability"],
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)


def render_ner(result: dict, text: str) -> None:
    if result.get("error"):
        st.error(result["error"])
        return

    entities = result["entities"]
    counts = result["counts"]

    cols = st.columns(4)
    cols[0].metric("Entities found", len(entities))
    cols[1].metric("Distinct types", len(counts))
    cols[2].metric("Model", result["model_name"].split("(")[0].strip())
    cols[3].metric("Latency", f"{result['latency_ms']:.0f} ms")

    if not entities:
        st.info("No entities detected in this text.")
        return

    st.markdown("##### Highlighted article")
    st.markdown(highlight_entities(text, entities), unsafe_allow_html=True)

    st.markdown("##### Entity breakdown")
    left, right = st.columns([1, 2])
    with left:
        st.bar_chart(pd.DataFrame({"count": counts}), height=260)
    with right:
        frame = pd.DataFrame(
            [{"text": e["text"], "label": e["label"], "start": e["start"]} for e in entities]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True, height=260)


def render_summary(result: dict, text: str) -> None:
    if result.get("error"):
        st.error(result["error"])
        return

    summary = result.get("summary", "")
    source_words = len(text.split())
    summary_words = len(summary.split())
    ratio = (summary_words / source_words) if source_words else 0.0

    cols = st.columns(4)
    cols[0].metric("Source words", source_words)
    cols[1].metric("Summary words", summary_words)
    cols[2].metric("Compression", f"{ratio:.0%}")
    cols[3].metric("Latency", f"{result['latency_ms']:.0f} ms")

    st.markdown("##### Generated summary")
    st.success(summary or "(empty)")
    st.caption(f"{result['model_name']} · features: {result.get('features') or 'n/a'}")

    if result.get("sentences"):
        with st.expander("Highest-scoring source sentences"):
            for sentence, score in result["sentences"]:
                st.markdown(f"**{score:.3f}** — {sentence}")


def render_business(insight: dict) -> None:
    st.markdown(
        f"#### {insight['use_case']} &nbsp; {severity_badge(insight)}",
        unsafe_allow_html=True,
    )
    st.caption(insight["description"])

    cols = st.columns([1, 1, 2])
    cols[0].metric("Business signal", insight["business_label"])
    if insight.get("category"):
        confidence = insight.get("category_confidence")
        cols[1].metric(
            "Category",
            insight["category"],
            f"{confidence:.0%}" if confidence else None,
        )
    with cols[2]:
        st.markdown("**Recommended action**")
        st.info(insight["recommendation"])

    if insight["matched_signals"]:
        st.markdown("**Trigger terms**")
        st.markdown(
            " ".join(
                f"<code style='background:#eef;padding:2px 6px;border-radius:4px'>"
                f"{html.escape(term)}</code>"
                for term in insight["matched_signals"]
            ),
            unsafe_allow_html=True,
        )

    if insight["key_entities"]:
        st.markdown("**Entities that matter for this use case**")
        frame = pd.DataFrame(
            [{"entity": e["text"], "type": e["label"]} for e in insight["key_entities"]]
        )
        st.dataframe(frame, use_container_width=True, hide_index=True)
    else:
        st.caption(
            "No entities available for this use case. Entities come from the NER "
            "task — switch to **Named Entity Recognition**, or run the "
            "**Intelligence Report** to combine all three."
        )


def render_model_card(entry: dict, family: str) -> None:
    st.markdown(f"#### {entry['name']}")
    st.caption(f"{family} — {catalog.FAMILY_BLURB[family]}")

    cols = st.columns(3)
    cols[0].markdown(f"**Type**\n\n`{entry['type']}`")
    cols[1].markdown(f"**Features**\n\n{entry.get('features') or 'n/a'}")
    ok, reason = registry.availability(entry)
    cols[2].markdown(f"**Status**\n\n{'ready' if ok else 'unavailable'}")

    if entry.get("notes"):
        st.info(entry["notes"])
    if not ok:
        st.warning(reason)

    if entry.get("metrics"):
        metrics = registry.load_metrics(entry["metrics"])
        if metrics:
            with st.expander("Recorded evaluation metrics", expanded=True):
                subset = metrics
                key = entry.get("metrics_key")
                if key and isinstance(metrics, dict):
                    summary = metrics.get("validation_summary_metrics", {})
                    if key in summary:
                        subset = summary[key]
                st.json(subset, expanded=False)

    files = list(entry.get("files", {}).values()) + list(entry.get("dirs", []))
    if files:
        with st.expander("Artifact paths"):
            for rel in files:
                present = paths.exists(rel) or paths.dir_has_weights(rel)
                st.markdown(f"{'✅' if present else '❌'} `{rel}`")


def model_picker(task: str, key_prefix: str):
    """Family + model selectors for one task. Returns (family, entry) or (None, None)."""
    families = [f for f in catalog.FAMILIES if catalog.CATALOG[task].get(f)]
    family = st.selectbox(
        "Model family",
        families,
        key=f"{key_prefix}_family",
        help="The three families the specification requires.",
    )
    st.caption(catalog.FAMILY_BLURB[family])

    options = registry.available_models(task, family)
    labels = {
        f"{opt['name']}{'' if opt['available'] else '  (unavailable)'}": opt
        for opt in options
    }
    choice = st.selectbox("Model", list(labels), key=f"{key_prefix}_model")
    entry = labels[choice]

    if not entry["available"]:
        st.warning(entry["reason"])
        return family, None
    return family, entry


def best_available(task: str):
    """Pick a model for the combined report: transformer first, then DL, then ML."""
    for family in (catalog.FAMILY_TRANSFORMER, catalog.FAMILY_DL, catalog.FAMILY_ML):
        for entry in registry.available_models(task, family):
            if entry["available"]:
                return family, entry
    return None, None


def read_upload(upload) -> str:
    """Extract article text from an uploaded txt, md or csv file."""
    raw = upload.read()
    name = upload.name.lower()
    if name.endswith(".csv"):
        frame = pd.read_csv(io.BytesIO(raw))
        st.caption(f"{len(frame)} rows loaded from {upload.name}")
        text_columns = [c for c in frame.columns if frame[c].dtype == object] or list(
            frame.columns
        )
        column = st.selectbox("Text column", text_columns, key="csv_column")
        row = st.number_input(
            "Row", min_value=0, max_value=max(len(frame) - 1, 0), value=0, step=1
        )
        return str(frame.iloc[int(row)][column])
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
st.sidebar.title("📰 News Intelligence")
st.sidebar.caption("Classification · NER · Summarization")

username = st.sidebar.text_input("Analyst", value=os.environ.get("APP_USER", "analyst"))

use_case = st.sidebar.selectbox(
    "Business use case",
    ["Technical output only"] + business.USE_CASE_NAMES,
    help="Reads the model output the way this audience needs it.",
)
active_use_case = None if use_case == "Technical output only" else use_case

task_label = st.sidebar.radio("Task", list(TASK_CHOICES) + [REPORT_CHOICE])

selected_family = selected_entry = None
if task_label != REPORT_CHOICE:
    task = TASK_CHOICES[task_label]
    selected_family, selected_entry = model_picker(task, "main")
    compare = st.sidebar.checkbox(
        "Compare every available model for this task", value=False
    )
else:
    task = None
    compare = False

with st.sidebar.expander("Advanced options"):
    options = {
        "max_len": st.slider("Max input tokens", 64, 512, 256, 32),
        "pooling": st.selectbox(
            "BiLSTM pooling",
            ["last_hidden", "mean"],
            help=(
                "The checkpoint pins down every layer except how the 256-d vector "
                "reaching the classifier head is formed. Try both and keep the one "
                "that agrees with the recorded metrics."
            ),
        ),
        "top_k_sentences": st.slider("Extractive sentences", 1, 6, 2),
        "max_words": st.slider("Summary word budget", 20, 200, 75, 5),
        "num_beams": st.slider("Beam width (transformer)", 1, 8, 4),
        "max_summary_tokens": st.slider("Max summary tokens", 16, 128, 48, 8),
    }

with st.sidebar.expander("System status", expanded=False):
    st.markdown(f"**Artifacts**\n\n`{paths.storage_backend()}`")
    st.markdown(f"**Compute**\n\n`{registry.device_name()}`")
    ok, detail = db.health()
    st.markdown(f"**Inference log**\n\n{'✅' if ok else '⚠️'} `{detail}`")
    if not db.is_remote():
        st.caption("Set DB_URL to log to AWS RDS instead of local SQLite.")


# --------------------------------------------------------------------------- #
# Main panel
# --------------------------------------------------------------------------- #
st.title("Multi-Task News Intelligence System")
st.caption(
    "From-scratch baselines and fine-tuned transformers over the Microsoft PENS "
    "news corpus, with inference logging and S3-backed model loading."
)

source_tab, upload_tab = st.tabs(["Paste article", "Upload file"])
st.session_state.setdefault("article", "")

with source_tab:
    if st.button("Load sample article", use_container_width=False):
        st.session_state["article"] = SAMPLE_ARTICLE
    article = st.text_area(
        "News article",
        height=240,
        placeholder="Paste the full text of a news article here...",
        key="article",
    )
with upload_tab:
    upload = st.file_uploader("Upload .txt, .md or .csv", type=["txt", "md", "csv"])
    if upload is not None:
        article = read_upload(upload)
        st.text_area("Extracted text", value=article, height=200, disabled=True)

run_clicked = st.button("Analyse", type="primary", use_container_width=True)

result_tab, card_tab, log_tab = st.tabs(["Result", "Model card", "Activity log"])

with result_tab:
    if not run_clicked:
        st.info("Paste or upload an article, then press **Analyse**.")
    elif not (article or "").strip():
        st.warning("No text to analyse.")
    elif task_label == REPORT_CHOICE:
        selections = {}
        missing = []
        for each_task in catalog.TASKS:
            family, entry = best_available(each_task)
            if entry is None:
                missing.append(catalog.TASK_LABELS[each_task])
            else:
                selections[each_task] = (family, entry)

        if missing:
            st.warning("No usable model for: " + ", ".join(missing))

        if selections:
            with st.spinner("Running all available tasks..."):
                report = contracts.run_intelligence_report(
                    article,
                    selections,
                    options=options,
                    username=username,
                    use_case=active_use_case,
                )

            if report["business"]:
                render_business(report["business"])
                st.code(business.briefing_line(report["business"]), language=None)
                st.divider()

            outputs = report["outputs"]
            if catalog.CLASSIFICATION in outputs:
                st.markdown("### Classification")
                render_classification(outputs[catalog.CLASSIFICATION])
                st.divider()
            if catalog.SUMMARIZATION in outputs:
                st.markdown("### Summary")
                render_summary(outputs[catalog.SUMMARIZATION], article)
                st.divider()
            if catalog.NER in outputs:
                st.markdown("### Entities")
                render_ner(outputs[catalog.NER], article)
    elif selected_entry is None:
        st.error(
            "The selected model has no usable weights. Pick another model, or "
            "open the Model card tab to see what is missing."
        )
    else:
        with st.spinner(f"Running {selected_entry['name']}..."):
            result = contracts.run(
                task,
                selected_family,
                selected_entry,
                article,
                options=options,
                username=username,
                use_case=active_use_case,
            )

        if result.get("business"):
            render_business(result["business"])
            st.divider()

        if task == catalog.CLASSIFICATION:
            render_classification(result)
        elif task == catalog.NER:
            render_ner(result, article)
        else:
            render_summary(result, article)

        if compare:
            st.divider()
            st.markdown("### Model comparison for this task")
            rows = []
            for family in catalog.FAMILIES:
                for entry in registry.available_models(task, family):
                    if not entry["available"]:
                        rows.append(
                            {
                                "Family": family,
                                "Model": entry["name"],
                                "Features": entry.get("features"),
                                "Output": "unavailable",
                                "Confidence": None,
                                "ms": None,
                            }
                        )
                        continue
                    other = contracts.run(
                        task,
                        family,
                        entry,
                        article,
                        options=options,
                        username=username,
                        use_case=None,
                    )
                    if task == catalog.CLASSIFICATION:
                        output = other.get("label") or other.get("error")
                    elif task == catalog.NER:
                        output = (
                            f"{len(other.get('entities', []))} entities"
                            if not other.get("error")
                            else other["error"]
                        )
                    else:
                        output = (other.get("summary") or other.get("error") or "")[:160]
                    rows.append(
                        {
                            "Family": family,
                            "Model": entry["name"],
                            "Features": entry.get("features"),
                            "Output": output,
                            "Confidence": other.get("confidence"),
                            "ms": round(other.get("latency_ms", 0.0)),
                        }
                    )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with card_tab:
    if task_label == REPORT_CHOICE:
        st.caption("The combined report picks the best available model per task.")
        for each_task in catalog.TASKS:
            family, entry = best_available(each_task)
            st.markdown(f"### {catalog.TASK_LABELS[each_task]}")
            if entry is None:
                st.warning("No usable model for this task yet.")
            else:
                render_model_card(entry, family)
            st.divider()
    elif selected_family:
        chosen = selected_entry
        if chosen is None:
            options_list = registry.available_models(task, selected_family)
            chosen = options_list[0] if options_list else None
        if chosen:
            render_model_card(chosen, selected_family)

with log_tab:
    st.markdown("### Inference log")
    st.caption(
        f"Backend: {db.target()} — every prediction is recorded with task, model "
        "family, model name, input size, output, latency and business signal."
    )
    stats = db.stats()
    if stats:
        cols = st.columns(4)
        cols[0].metric("Total inferences", stats.get("total", 0))
        cols[1].metric("Errors", stats.get("errors", 0))
        cols[2].metric("Mean latency", f"{stats.get('mean_latency_ms') or 0:.0f} ms")
        cols[3].metric("Tasks used", len(stats.get("by_task", {})))
        if stats.get("by_task"):
            st.bar_chart(pd.DataFrame({"count": stats["by_task"]}), height=200)

    rows = db.recent(50)
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("No inferences logged yet.")
