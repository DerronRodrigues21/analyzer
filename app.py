"""Local-only interactive Streamlit dashboard for analyzer."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyzer.dynamics import compute_dynamics
from analyzer.parser import load_chat
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.rag import (
    build_chat_messages,
    build_session_index,
    list_ollama_models,
    retrieve_context,
    stream_ollama_chat,
)
from analyzer.sentiment import score_turns, select_device
from analyzer.visualize import (
    make_activity_heatmap_fig,
    make_dynamics_fig,
    make_emotion_breakdown_fig,
    make_model_comparison_fig,
    make_sentiment_timeline_fig,
)

DEMO_PATH = Path(__file__).parent / "data" / "sample" / "demo_chat.txt"

st.set_page_config(page_title="analyzer — Local Chat NLP", layout="wide")
st.title("analyzer")
st.caption(
    "100% local NLP & conversational dynamics dashboard. "
    "Uploaded files stay on this machine and are processed in a temporary file."
)

with st.sidebar:
    st.header("Input & Settings")
    uploaded = st.file_uploader(
        "Upload chat log (.txt, .html, or .csv)",
        type=["txt", "html", "htm", "csv"],
    )
    use_demo = st.button("Load Demo Chat", use_container_width=True)
    if use_demo:
        st.session_state["use_demo"] = True
    if uploaded is not None:
        st.session_state["use_demo"] = False

    anonymize = st.checkbox("Anonymize speakers (Speaker A / B)", value=True)
    fast_mode = st.checkbox("Fast mode (VADER baseline only)", value=False)
    session_gap = st.slider("Session gap (minutes)", 30, 720, 180, step=30)
    turn_gap = st.slider("Burst turn merge window (minutes)", 1, 10, 2, step=1)
    run_btn = st.button("Run Analysis", type="primary", use_container_width=True)


def _load_selected_input() -> tuple[Path | None, bool]:
    if uploaded is not None:
        suffix = Path(uploaded.name).suffix or ".txt"
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
        tmp.write(uploaded.getvalue())
        tmp.close()
        return Path(tmp.name), True
    if st.session_state.get("use_demo", False) and DEMO_PATH.exists():
        return DEMO_PATH, False
    return None, False


if run_btn:
    path, is_temp = _load_selected_input()
    if path is None:
        st.warning("Upload a chat file or click **Load Demo Chat** first.")
        st.stop()

    try:
        with st.spinner("Parsing and preprocessing..."):
            df = load_chat(path)
            if anonymize:
                df, _ = anonymize_dataframe(df)
            messages_df, turns_df = assign_sessions_and_turns(
                df, session_gap_minutes=session_gap, turn_gap_minutes=turn_gap
            )
    finally:
        if is_temp:
            path.unlink(missing_ok=True)

    device = None if fast_mode else select_device()
    label = "Scoring with VADER..." if fast_mode else f"Running transformers on `{device}`..."
    with st.spinner(label):
        scored_turns, emotion_labels = score_turns(
            turns_df, fast=fast_mode, batch_size=32, device=device
        )
        metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)

    st.session_state["results"] = (messages_df, scored_turns, metrics)
    st.session_state["session_index"] = build_session_index(messages_df, scored_turns)
    # Reset per-run audit and chat state
    st.session_state.pop("audit_sample_idx", None)
    st.session_state.pop("audit_labels", None)
    st.session_state["rag_messages"] = []
    st.session_state.pop("rag_pending_prompt", None)

if "results" not in st.session_state:
    st.info(
        "Click **Load Demo Chat** and **Run Analysis** in the sidebar, "
        "or upload your own timestamped `.txt`, `.html`, or `.csv` log."
    )
    st.stop()

messages_df, scored_turns, metrics = st.session_state["results"]
if "session_index" not in st.session_state:
    st.session_state["session_index"] = build_session_index(messages_df, scored_turns)
session_index = st.session_state["session_index"]
ov = metrics["overview"]

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Messages", f"{ov['total_messages']:,}")
c2.metric("Text Turns", f"{ov['total_turns']:,}")
c3.metric("Sessions", f"{ov['total_sessions']:,}")
c4.metric("Active Days", f"{ov['active_days']:,}")
mir_r = metrics["mirroring"]["r"]
c5.metric("Mirroring (r)", f"{mir_r:.2f}" if mir_r is not None else "N/A")

tab_tl, tab_emo, tab_hm, tab_dyn, tab_cmp, tab_audit, tab_rag = st.tabs(
    [
        "Timeline",
        "Emotions",
        "Activity Heatmap",
        "Dynamics",
        "Model Comparison",
        "Inspect & Audit",
        "Ask Local AI (Ollama)",
    ]
)

with tab_tl:
    st.pyplot(make_sentiment_timeline_fig(metrics), use_container_width=True)
with tab_emo:
    st.pyplot(make_emotion_breakdown_fig(metrics), use_container_width=True)
with tab_hm:
    st.pyplot(make_activity_heatmap_fig(metrics), use_container_width=True)
with tab_dyn:
    st.pyplot(make_dynamics_fig(messages_df, metrics), use_container_width=True)
with tab_cmp:
    cmp_fig = make_model_comparison_fig(scored_turns, metrics)
    if cmp_fig is not None:
        st.pyplot(cmp_fig, use_container_width=True)
    else:
        st.info("Disable **Fast mode** to compare VADER against Twitter-RoBERTa.")

# ---------------------------------------------------------------------------
# Tab 6: Inspect & Audit
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("Turn Prediction Browser")
    has_roberta = "sent_score" in scored_turns.columns and "sent_label" in scored_turns.columns
    emo_cols = [
        c for c in scored_turns.columns
        if c.startswith("emo_") and c != "emo_neutral"
    ]

    if scored_turns.empty:
        st.info("No text turns available to inspect.")
    else:
        view_options = ["Most Positive", "Most Negative", "Contains Emoji"]
        if has_roberta:
            view_options.insert(2, "Biggest VADER vs. RoBERTa Disagreements")
        if emo_cols:
            view_options.append("By Emotion")

        f1, f2, f3, f4 = st.columns([2, 1.4, 2, 1.2])
        view_mode = f1.selectbox("Sort / filter view", view_options, key="audit_view")
        speaker_opts = ["All"] + list(ov.get("speakers", []))
        speaker_filter = f2.selectbox("Speaker", speaker_opts, key="audit_speaker")
        keyword = f3.text_input("Keyword search", "", key="audit_keyword").strip()
        n_rows = f4.slider("Rows", 10, 100, 25, step=5, key="audit_rows")

        chosen_emo = None
        if view_mode == "By Emotion" and emo_cols:
            emo_names = sorted(c[4:] for c in emo_cols)
            chosen_emo = st.selectbox("Emotion", emo_names, key="audit_emotion")

        work = scored_turns.copy()
        if speaker_filter != "All":
            work = work[work["sender"] == speaker_filter]
        if keyword:
            work = work[work["text"].astype(str).str.contains(keyword, case=False, na=False, regex=False)]

        if view_mode == "Most Positive":
            work = work.sort_values("sentiment_score", ascending=False)
        elif view_mode == "Most Negative":
            work = work.sort_values("sentiment_score", ascending=True)
        elif view_mode == "Biggest VADER vs. RoBERTa Disagreements" and has_roberta:
            work = work.assign(
                abs_diff=(work["sent_score"].astype(float) - work["vader_compound"].astype(float)).abs()
            ).sort_values("abs_diff", ascending=False)
        elif view_mode == "Contains Emoji":
            work = work[work["emoji_count"] > 0].sort_values("sentiment_score", ascending=True)
        elif view_mode == "By Emotion" and chosen_emo:
            work = work.sort_values(f"emo_{chosen_emo}", ascending=False)

        display_cols = [
            "timestamp",
            "sender",
            "text",
            "sentiment_label",
            "sentiment_score",
            "vader_label",
            "vader_compound",
        ]
        if "top_non_neutral_emotion" in work.columns:
            display_cols.extend(["top_non_neutral_emotion", "top_non_neutral_score"])
        if view_mode == "By Emotion" and chosen_emo:
            display_cols.append(f"emo_{chosen_emo}")
        if "abs_diff" in work.columns:
            display_cols.append("abs_diff")

        available_cols = [c for c in display_cols if c in work.columns]
        st.dataframe(work[available_cols].head(n_rows), use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("Human Accuracy Spot-Check")
        st.caption(
            "Grade a random sample of turns yourself to measure real-world accuracy "
            "on sarcasm, slang, and inside jokes for this specific chat."
        )

        a1, a2, a3 = st.columns([1.2, 2.2, 1.4])
        sample_size = a1.selectbox("Sample size", [10, 15, 20, 30], index=1, key="audit_sample_size")
        blind_mode = a2.checkbox(
            "Hide model predictions while grading",
            value=True,
            key="audit_blind",
        )
        new_sample_btn = a3.button("New Random Sample", use_container_width=True)

        max_avail = len(scored_turns)
        actual_size = min(int(sample_size), max_avail)
        if new_sample_btn or "audit_sample_idx" not in st.session_state:
            rng = scored_turns.sample(n=actual_size, random_state=None).index.tolist()
            st.session_state["audit_sample_idx"] = rng
            st.session_state["audit_labels"] = {idx: "Skip" for idx in rng}

        sample_indices: list[int] = [
            i for i in st.session_state["audit_sample_idx"] if i in scored_turns.index
        ]
        if "audit_labels" not in st.session_state:
            st.session_state["audit_labels"] = {}

        grade_options = ["Skip", "Positive", "Neutral", "Negative"]
        for pos_num, idx in enumerate(sample_indices, start=1):
            row = scored_turns.loc[idx]
            ts_txt = pd.to_datetime(row["timestamp"]).strftime("%b %d, %Y %H:%M")
            left, right = st.columns([3.5, 1.8])
            with left:
                st.markdown(f"**#{pos_num} · {row['sender']}** ({ts_txt})")
                st.write(str(row["text"]))
                if not blind_mode:
                    meta = f"Primary: `{row['sentiment_label']}` ({float(row['sentiment_score']):+.2f}) · VADER: `{row['vader_label']}` ({float(row['vader_compound']):+.2f})"
                    if row.get("top_non_neutral_emotion"):
                        meta += f" · Emotion: `{row['top_non_neutral_emotion']}`"
                    st.caption(meta)
            with right:
                prev = st.session_state["audit_labels"].get(idx, "Skip")
                choice = st.radio(
                    f"Label #{pos_num}",
                    grade_options,
                    index=grade_options.index(prev) if prev in grade_options else 0,
                    horizontal=True,
                    label_visibility="collapsed",
                    key=f"audit_radio_{idx}",
                )
                st.session_state["audit_labels"][idx] = choice
            st.markdown("---")

        graded_rows = []
        for idx in sample_indices:
            human = st.session_state["audit_labels"].get(idx, "Skip")
            if human == "Skip":
                continue
            r = scored_turns.loc[idx]
            human_low = human.lower()
            primary_pred = str(r["sentiment_label"]).lower()
            vader_pred = str(r["vader_label"]).lower()
            graded_rows.append(
                {
                    "text": str(r["text"]),
                    "human": human_low,
                    "primary_pred": primary_pred,
                    "primary_score": round(float(r["sentiment_score"]), 3),
                    "vader_pred": vader_pred,
                    "vader_score": round(float(r["vader_compound"]), 3),
                    "primary_ok": human_low == primary_pred,
                    "vader_ok": human_low == vader_pred,
                }
            )

        if graded_rows:
            gdf = pd.DataFrame(graded_rows)
            primary_name = "RoBERTa" if has_roberta else "VADER"
            primary_acc = 100.0 * float(gdf["primary_ok"].mean())
            vader_acc = 100.0 * float(gdf["vader_ok"].mean())

            m1, m2, m3 = st.columns(3)
            m1.metric("Graded Turns", f"{len(gdf)} / {len(sample_indices)}")
            m2.metric(
                f"{primary_name} Accuracy",
                f"{primary_acc:.1f}%",
                f"{int(gdf['primary_ok'].sum())}/{len(gdf)} exact",
            )
            if has_roberta:
                m3.metric(
                    "VADER Baseline Accuracy",
                    f"{vader_acc:.1f}%",
                    f"{int(gdf['vader_ok'].sum())}/{len(gdf)} exact",
                )

            mismatches = gdf[~gdf["primary_ok"]][
                ["text", "human", "primary_pred", "primary_score", "vader_pred"]
            ]
            if not mismatches.empty:
                st.markdown(f"**Mismatched turns ({len(mismatches)})**")
                st.dataframe(mismatches, use_container_width=True, hide_index=True)
            else:
                st.success("100% agreement on every graded turn so far!")
        else:
            st.info("Select Positive, Neutral, or Negative on any sampled turn above to compute accuracy.")

# ---------------------------------------------------------------------------
# Tab 7: Ask Local AI (Ollama)
# ---------------------------------------------------------------------------
with tab_rag:
    st.subheader("Ask Local AI (100% Offline via Ollama)")
    st.caption(
        "Converse directly about this chat using hybrid local retrieval "
        "(BM25 + month/year + sentiment/emotion + disagreement excerpts). "
        "All prompts stay on localhost."
    )

    r1, r2, r3, r4 = st.columns([2.6, 1.1, 1.3, 1.0])
    ollama_url = r1.text_input(
        "Ollama URL",
        value="http://localhost:11434",
        key="ollama_url",
    )
    refresh_models = r2.button("Refresh Models", use_container_width=True)
    top_k = r3.slider("Top-K sessions", 3, 12, 6, step=1, key="rag_top_k")
    clear_chat = r4.button("Clear Chat", use_container_width=True)

    if clear_chat:
        st.session_state["rag_messages"] = []
        st.session_state.pop("rag_pending_prompt", None)

    if refresh_models or "ollama_status" not in st.session_state or st.session_state.get("ollama_last_url") != ollama_url:
        st.session_state["ollama_status"] = list_ollama_models(ollama_url)
        st.session_state["ollama_last_url"] = ollama_url

    ollama_ok, ollama_models, ollama_err = st.session_state["ollama_status"]
    selected_model: str | None = None

    if ollama_ok and ollama_models:
        selected_model = st.selectbox("Local model", ollama_models, key="ollama_model")
    else:
        if not ollama_ok:
            st.info(
                f"Ollama is not reachable ({ollama_err})\n\n"
                "To enable local chat on your Mac:\n"
                "1. Install Ollama (`brew install ollama` or https://ollama.com/download)\n"
                "2. Start it and pull a model (for example `ollama pull qwen2.5:14b` or `ollama pull gemma3:12b`)\n"
                "3. Click **Refresh Models** above."
            )
        else:
            st.info(
                "Ollama is running, but no models are pulled yet. "
                "Run `ollama pull qwen2.5:14b` (or another model from https://ollama.com/library) "
                "and click **Refresh Models**."
            )

        with st.expander("Preview local RAG retrieval (no Ollama needed)"):
            preview_q = st.text_input(
                "Test retrieval query",
                value="Why did sentiment dip and peak over time?",
                key="rag_preview_q",
            )
            if preview_q:
                ctx_text, sel_docs = retrieve_context(
                    preview_q, session_index, scored_turns, metrics, top_k=top_k
                )
                st.caption(f"Retrieved {len(sel_docs)} session(s).")
                st.code(ctx_text[:4000], language="text")

    if "rag_messages" not in st.session_state:
        st.session_state["rag_messages"] = []

    starter_prompts = [
        "Why did sentiment dip and peak over time?",
        "Check for sarcasm or mislabeled emoji turns",
        "Summarize the overall dynamic between the speakers",
    ]
    s1, s2, s3 = st.columns(3)
    for col, prompt_txt in zip((s1, s2, s3), starter_prompts):
        if col.button(prompt_txt, use_container_width=True, disabled=selected_model is None):
            st.session_state["rag_pending_prompt"] = prompt_txt

    for msg in st.session_state["rag_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            sources = msg.get("sources") or []
            if sources:
                with st.expander(f"Sources inspected ({len(sources)} sessions)"):
                    for s in sources:
                        st.markdown(
                            f"- **Session {s['session_id']}** · `{s['date_start']}` → `{s['date_end']}` "
                            f"· turns={s['turn_count']} · mean_sent=`{s['mean_sentiment']:+.2f}`"
                        )

    typed_prompt = st.chat_input(
        "Ask about tone shifts, specific months, sarcasm, or model disagreements...",
        disabled=selected_model is None,
    )
    active_prompt = typed_prompt or st.session_state.pop("rag_pending_prompt", None)

    if active_prompt and selected_model:
        st.session_state["rag_messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        ctx_text, selected_docs = retrieve_context(
            active_prompt, session_index, scored_turns, metrics, top_k=top_k
        )
        prior_history = st.session_state["rag_messages"][:-1]
        ollama_msgs = build_chat_messages(ctx_text, prior_history, active_prompt)

        with st.chat_message("assistant"):
            try:
                reply = st.write_stream(
                    stream_ollama_chat(
                        model=selected_model,
                        messages=ollama_msgs,
                        base_url=ollama_url,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                reply = f"Error calling Ollama model `{selected_model}`: {exc}"
                st.error(reply)

            source_meta = [
                {
                    "session_id": d["session_id"],
                    "date_start": d["date_start"],
                    "date_end": d["date_end"],
                    "turn_count": d["turn_count"],
                    "mean_sentiment": d["mean_sentiment"],
                }
                for d in selected_docs
            ]
            if source_meta:
                with st.expander(f"Sources inspected ({len(source_meta)} sessions)"):
                    for s in source_meta:
                        st.markdown(
                            f"- **Session {s['session_id']}** · `{s['date_start']}` → `{s['date_end']}` "
                            f"· turns={s['turn_count']} · mean_sent=`{s['mean_sentiment']:+.2f}`"
                        )

        st.session_state["rag_messages"].append(
            {"role": "assistant", "content": str(reply), "sources": source_meta}
        )
