"""Local-only interactive Streamlit dashboard for analyzer."""

from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from analyzer.dynamics import compute_dynamics
from analyzer.nuance import (
    load_glossary,
    run_llm_cascade_judge,
    select_cascade_candidates,
)
from analyzer.parser import load_chat
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.rag import (
    build_chat_messages,
    build_session_index,
    list_ollama_models,
    retrieve_context,
    stream_ollama_chat,
)
from analyzer.sentiment import AnalysisCancelledError, score_turns, select_device
from analyzer.tracker import (
    DEFAULT_RUNS_DIR,
    clear_run_history,
    load_run_history,
    make_run_comparison_fig,
    save_run_snapshot,
    update_run_audit_accuracy,
)
from analyzer.visualize import (
    make_activity_heatmap_fig,
    make_dynamics_fig,
    make_emotion_breakdown_fig,
    make_model_comparison_fig,
    make_sentiment_timeline_fig,
)

DEMO_PATH = Path(__file__).parent / "data" / "sample" / "demo_chat.txt"

st.set_page_config(page_title="Analyzer", layout="wide")

# Tighten excessive default top padding in both main canvas and sidebar
st.markdown(
    """
    <style>
      .block-container {
          padding-top: 1.15rem !important;
          padding-bottom: 2rem !important;
      }
      [data-testid="stSidebarHeader"] {
          padding-top: 0.4rem !important;
          padding-bottom: 0.15rem !important;
          height: auto !important;
          min-height: 0 !important;
      }
      [data-testid="stSidebarUserContent"] {
          padding-top: 0.2rem !important;
      }
      [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
          margin-top: 0.1rem !important;
          padding-top: 0 !important;
      }
      section.main [data-testid="stFileUploaderDropzone"] {
          min-height: 8.5rem !important;
          padding: 2rem 1.5rem !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _parse_inline_notes(raw: str) -> dict[str, str]:
    notes: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        term, meaning = line.split(":", 1)
        if term.strip() and meaning.strip():
            notes[term.strip()] = meaning.strip()
    return notes


def _build_active_glossary(
    custom_file: object,
    inline_notes_raw: str,
) -> dict:
    extra_notes = _parse_inline_notes(inline_notes_raw)
    custom_path: Path | None = None
    try:
        if custom_file is not None:
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".json")
            tmp.write(custom_file.getvalue())
            tmp.close()
            custom_path = Path(tmp.name)
        return load_glossary(custom_path=custom_path, extra_nuance_notes=extra_notes)
    finally:
        if custom_path is not None:
            custom_path.unlink(missing_ok=True)


def _start_analysis_job(
    selected_file: dict,
    *,
    anonymize: bool,
    fast_mode: bool,
    normalize_slang: bool,
    session_gap: int,
    turn_gap: int,
    save_runs: bool,
    run_tag: str,
    glossary: dict,
) -> None:
    cancel_event = threading.Event()
    job: dict = {
        "cancel_event": cancel_event,
        "progress": 0.04,
        "stage": "Parsing chat log...",
        "done": False,
        "cancelled": False,
        "error": None,
        "output": None,
    }

    def _worker() -> None:
        tmp_path: Path | None = None
        try:
            if selected_file.get("bytes") is not None:
                suffix = Path(selected_file["name"]).suffix or ".txt"
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
                tmp.write(selected_file["bytes"])
                tmp.close()
                input_path = Path(tmp.name)
                tmp_path = input_path
            else:
                input_path = Path(selected_file["path"])

            if cancel_event.is_set():
                raise AnalysisCancelledError("Cancelled before parsing.")

            df = load_chat(input_path)
            if anonymize:
                df, _ = anonymize_dataframe(df)

            job["progress"] = 0.12
            job["stage"] = "Segmenting sessions & merging turns..."
            messages_df, turns_df = assign_sessions_and_turns(
                df, session_gap_minutes=session_gap, turn_gap_minutes=turn_gap
            )

            device = None if fast_mode else select_device()

            def _on_progress(frac: float, msg: str) -> None:
                job["progress"] = min(0.92, max(0.12, frac))
                job["stage"] = msg

            scored_turns, emotion_labels = score_turns(
                turns_df,
                fast=fast_mode,
                batch_size=32,
                device=device,
                glossary=glossary,
                normalize=normalize_slang,
                cancel_event=cancel_event,
                progress_cb=_on_progress,
            )

            if cancel_event.is_set():
                raise AnalysisCancelledError("Cancelled before computing dynamics.")

            job["progress"] = 0.94
            job["stage"] = "Computing metrics & timelines..."
            metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)

            saved_info = None
            if save_runs:
                job["progress"] = 0.97
                job["stage"] = "Saving local run snapshot..."
                stage_name = (
                    "vader_fast"
                    if fast_mode
                    else ("roberta_norm" if normalize_slang else "roberta_raw")
                )
                rec, run_folder, cmp_graph = save_run_snapshot(
                    messages_df,
                    scored_turns,
                    metrics,
                    stage=stage_name,
                    tag=run_tag,
                    normalize=normalize_slang,
                    fast=fast_mode,
                    anonymize=anonymize,
                )
                saved_info = (rec["run_id"], str(run_folder), str(cmp_graph) if cmp_graph else "")

            job["progress"] = 1.0
            job["stage"] = "Done"
            job["output"] = (
                messages_df,
                scored_turns,
                metrics,
                emotion_labels,
                glossary,
                saved_info,
            )
        except AnalysisCancelledError:
            job["cancelled"] = True
        except Exception as exc:  # noqa: BLE001
            job["error"] = str(exc)
        finally:
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)
            job["done"] = True

    thread = threading.Thread(target=_worker, daemon=True)
    job["thread"] = thread
    st.session_state["analysis_job"] = job
    st.session_state.pop("stopped_notice", None)
    thread.start()


has_results = "results" in st.session_state
active_job = st.session_state.get("analysis_job")
is_running = active_job is not None and not active_job["done"]
sidebar_rerun_clicked = False
sidebar_new_file_clicked = False

# ---------------------------------------------------------------------------
# Left Sidebar: Settings only (plus Active File card once results exist)
# ---------------------------------------------------------------------------
with st.sidebar:
    if has_results:
        st.subheader("Active File")
        cur_file = st.session_state.get("selected_file") or {"name": "Loaded chat"}
        st.caption(f"📄 **{cur_file['name']}**")
        sidebar_upload = st.file_uploader(
            "Replace chat file",
            type=["txt", "html", "htm", "csv"],
            key="sidebar_file_uploader",
            disabled=is_running,
        )
        if sidebar_upload is not None:
            sig = (sidebar_upload.name, sidebar_upload.size)
            if st.session_state.get("last_sidebar_upload_sig") != sig:
                st.session_state["last_sidebar_upload_sig"] = sig
                st.session_state["selected_file"] = {
                    "name": sidebar_upload.name,
                    "bytes": sidebar_upload.getvalue(),
                    "path": None,
                }
        sb1, sb2 = st.columns(2)
        sidebar_rerun_clicked = sb1.button(
            "Re-run",
            type="primary",
            use_container_width=True,
            disabled=is_running or "selected_file" not in st.session_state,
        )
        sidebar_new_file_clicked = sb2.button(
            "New File",
            use_container_width=True,
            disabled=is_running,
        )
        st.divider()

    st.subheader("Settings")
    anonymize = st.checkbox("Anonymize speakers (Speaker A / B)", value=True, disabled=is_running)
    fast_mode = st.checkbox("Fast mode (VADER baseline only)", value=False, disabled=is_running)
    normalize_slang = st.checkbox(
        "Normalize shorthand slang (Level 1)",
        value=True,
        help="Expands unambiguous shorthand (u, rn, ngl, icl, wbu) before scoring. "
        "Leaves context-dependent emojis (😭, 💀) untouched for context-aware judging.",
        disabled=is_running,
    )
    session_gap = st.slider("Session gap (minutes)", 30, 720, 180, step=30, disabled=is_running)
    turn_gap = st.slider("Burst turn merge window (minutes)", 1, 10, 2, step=1, disabled=is_running)
    save_runs = st.checkbox(
        "Save runs & comparison graph locally",
        value=True,
        help="Saves each run to gitignored outputs/runs/ and updates outputs/runs/run_comparison.png.",
        disabled=is_running,
    )
    run_tag = st.text_input(
        "Run label (optional)",
        value="",
        placeholder="e.g. baseline, with_slang, after_judge",
        disabled=(not save_runs) or is_running,
    )

    with st.expander("Custom Slang & Nuance Notes"):
        custom_glossary_file = st.file_uploader(
            "Optional private glossary (.json)",
            type=["json"],
            key="custom_glossary_upload",
            disabled=is_running,
        )
        inline_notes_raw = st.text_area(
            "Extra nuance notes (one per line: `term: meaning`)",
            value="",
            placeholder="e.g.\nword: playful inside joke, usually positive",
            height=90,
            key="inline_nuance_notes",
            disabled=is_running,
        )

if sidebar_new_file_clicked:
    st.session_state.pop("results", None)
    st.session_state.pop("selected_file", None)
    st.session_state.pop("last_sidebar_upload_sig", None)
    st.session_state.pop("last_center_upload_sig", None)
    st.session_state.pop("judge_stats", None)
    st.session_state.pop("audit_sample_idx", None)
    st.session_state.pop("audit_labels", None)
    st.session_state["rag_messages"] = []
    st.rerun()

if sidebar_rerun_clicked and "selected_file" in st.session_state:
    active_glossary = _build_active_glossary(custom_glossary_file, inline_notes_raw)
    _start_analysis_job(
        st.session_state["selected_file"],
        anonymize=anonymize,
        fast_mode=fast_mode,
        normalize_slang=normalize_slang,
        session_gap=session_gap,
        turn_gap=turn_gap,
        save_runs=save_runs,
        run_tag=run_tag,
        glossary=active_glossary,
    )
    st.rerun()

# ---------------------------------------------------------------------------
# Main Area Header + Active Job Handling
# ---------------------------------------------------------------------------
st.title("Analyzer")

if st.session_state.get("last_error"):
    st.error(f"Analysis failed: {st.session_state.pop('last_error')}")

active_job = st.session_state.get("analysis_job")
if active_job is not None:
    if active_job["done"]:
        st.session_state.pop("analysis_job", None)
        if active_job["cancelled"]:
            st.session_state["stopped_notice"] = True
        elif active_job["error"]:
            st.session_state["last_error"] = active_job["error"]
        elif active_job["output"] is not None:
            (
                messages_df,
                scored_turns,
                metrics,
                emotion_labels,
                used_glossary,
                saved_info,
            ) = active_job["output"]
            st.session_state["results"] = (messages_df, scored_turns, metrics)
            st.session_state["emotion_labels"] = emotion_labels
            st.session_state["active_glossary"] = used_glossary
            st.session_state["session_index"] = build_session_index(messages_df, scored_turns)
            st.session_state.pop("judge_stats", None)
            st.session_state.pop("audit_sample_idx", None)
            st.session_state.pop("audit_labels", None)
            st.session_state["rag_messages"] = []
            st.session_state.pop("rag_pending_prompt", None)
            if saved_info is not None:
                run_id, run_folder, cmp_graph = saved_info
                st.session_state["current_run_id"] = run_id
                st.session_state["last_saved_folder"] = run_folder
                st.session_state["last_saved_graph"] = cmp_graph
            else:
                st.session_state.pop("current_run_id", None)
        st.rerun()
    else:
        cur_name = (st.session_state.get("selected_file") or {}).get("name", "chat")
        st.markdown(f"**Analyzing `{cur_name}`**")
        st.progress(float(active_job["progress"]), text=str(active_job["stage"]))
        if st.button("Stop Analysis", type="secondary", use_container_width=True):
            active_job["cancel_event"].set()
            active_job["thread"].join(timeout=2.5)
            st.session_state.pop("analysis_job", None)
            st.session_state["stopped_notice"] = True
            st.rerun()
        time.sleep(0.35)
        st.rerun()

# ---------------------------------------------------------------------------
# Full-Width Input Screen (aligned with Analyzer header before results exist)
# ---------------------------------------------------------------------------
if "results" not in st.session_state:
    if st.session_state.pop("stopped_notice", False):
        st.info("Analysis stopped.")

    center_upload = st.file_uploader(
        "Upload chat log (.txt, .html, or .csv)",
        type=["txt", "html", "htm", "csv"],
        key="center_file_uploader",
    )
    if center_upload is not None:
        sig = (center_upload.name, center_upload.size)
        if st.session_state.get("last_center_upload_sig") != sig:
            st.session_state["last_center_upload_sig"] = sig
            st.session_state["selected_file"] = {
                "name": center_upload.name,
                "bytes": center_upload.getvalue(),
                "path": None,
            }

    b1, b2 = st.columns(2)
    if b1.button("Load Demo Chat", use_container_width=True):
        if DEMO_PATH.exists():
            st.session_state["selected_file"] = {
                "name": DEMO_PATH.name,
                "bytes": None,
                "path": DEMO_PATH,
            }

    selected = st.session_state.get("selected_file")
    run_clicked = b2.button(
        "Run Analysis",
        type="primary",
        use_container_width=True,
        disabled=selected is None,
    )

    if selected is not None:
        st.caption(f"Ready: **{selected['name']}**")

    if run_clicked and selected is not None:
        active_glossary = _build_active_glossary(custom_glossary_file, inline_notes_raw)
        _start_analysis_job(
            selected,
            anonymize=anonymize,
            fast_mode=fast_mode,
            normalize_slang=normalize_slang,
            session_gap=session_gap,
            turn_gap=turn_gap,
            save_runs=save_runs,
            run_tag=run_tag,
            glossary=active_glossary,
        )
        st.rerun()

    st.stop()

messages_df, scored_turns, metrics = st.session_state["results"]
emotion_labels = st.session_state.get("emotion_labels", metrics.get("emotion_labels", []))
active_glossary = _build_active_glossary(custom_glossary_file, inline_notes_raw)
st.session_state["active_glossary"] = active_glossary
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

tab_tl, tab_emo, tab_hm, tab_dyn, tab_cmp, tab_audit, tab_rag, tab_hist = st.tabs(
    [
        "Timeline",
        "Emotions",
        "Activity Heatmap",
        "Dynamics",
        "Model Comparison",
        "Inspect & Audit",
        "Ask the Model",
        "Run History",
    ]
)

with tab_tl:
    st.pyplot(make_sentiment_timeline_fig(metrics), use_container_width=True)
    with st.expander("How to read this chart"):
        st.markdown(
            "- **Top graph (Mood over time):** Each dot is the average mood of that person's messages during that week (or month). "
            "`+1.0` = very positive/warm, `0.0` = neutral/matter-of-fact (the dashed line), `-1.0` = negative/frustrated.\n"
            "- **Bottom graph (How much you talked):** The height of each grey bar is simply the total number of messages sent that week (or month)."
        )
with tab_emo:
    st.pyplot(make_emotion_breakdown_fig(metrics), use_container_width=True)
    with st.expander("How to read this chart"):
        st.markdown(
            "- Shows the **top 10 specific feelings** the AI picked up across the conversation (ignoring plain neutral messages).\n"
            "- **Longer bar = that emotion showed up more strongly or more often** for that person. "
            "Comparing the two colors side by side shows how each person's emotional style differs."
        )
with tab_hm:
    st.pyplot(make_activity_heatmap_fig(metrics), use_container_width=True)
    with st.expander("How to read this chart"):
        st.markdown(
            "- **Left grid (When you talk most):** Rows are days of the week (`Mon–Sun`), columns are hours (`0` = midnight, `12` = noon, `23` = 11 pm). "
            "Darker blue squares = more messages sent at that day & time.\n"
            "- **Right grid (Mood by time of day):** Same day/hour grid, colored by vibe—**blue = warmer/more positive**, **red = more negative/stressed**, white = neutral or no messages."
        )
with tab_dyn:
    st.pyplot(make_dynamics_fig(messages_df, metrics), use_container_width=True)
    with st.expander("How to read this chart"):
        st.markdown(
            "- **Top-left (Session Initiation Share):** After a long quiet gap (default 3+ hours), who texts first to start a new conversation.\n"
            "- **Top-right (Reply Latency):** How many minutes each person usually takes to reply during an active chat. The thick black line in the box is the typical (median) reply time.\n"
            "- **Bottom-left (Content & Engagement Mix):** Compares how many plain texts, photos/videos/voice notes (`Media`), shared links (`Links`), and message reactions (`Reactions Rx`) each person had.\n"
            "- **Bottom-right (Emotional Mirroring):** Each dot is one conversation session. If the red trend line slopes upward (`r > 0`), it means when one person is in a good (or rough) mood, the other person's mood tends to match it."
        )
with tab_cmp:
    cmp_fig = make_model_comparison_fig(scored_turns, metrics)
    if cmp_fig is not None:
        st.pyplot(cmp_fig, use_container_width=True)
        with st.expander("How to read this chart"):
            st.markdown(
                "- Compares the **simple word-list model (VADER)** against the **smarter AI model (RoBERTa)** that understands slang and context.\n"
                "- **Left scatter plot:** Each dot is one message turn (yellow triangles have emojis). Dots near the diagonal dotted line mean both models agreed; dots far from the line are where slang/emojis tripped up the simpler model.\n"
                "- **Right grid (Confusion Matrix):** Counts how often the two models picked the same label (diagonal squares) vs. disagreed (off-diagonal squares)."
            )
    else:
        st.info("Disable **Fast mode** to compare VADER against Twitter-RoBERTa.")

# ---------------------------------------------------------------------------
# Tab 6: Inspect & Audit
# ---------------------------------------------------------------------------
with tab_audit:
    st.subheader("Level 3: Local LLM Nuance Judge (Cascade)")
    st.caption(
        "Routes ambiguous turns (context-dependent emojis like 😭/💀, slang like tf/na, "
        "and large VADER vs. RoBERTa disagreements) with surrounding messages to your local Ollama model "
        "and updates all charts with the context-aware scores."
    )

    if scored_turns.empty:
        st.info("No text turns available to inspect.")
    else:
        all_candidates = select_cascade_candidates(
            scored_turns, glossary=active_glossary, max_turns=len(scored_turns)
        )
        n_cand = len(all_candidates)
        judge_url = st.session_state.get("ollama_url", "http://localhost:11434")
        if "ollama_status" not in st.session_state:
            st.session_state["ollama_status"] = list_ollama_models(judge_url)
            st.session_state["ollama_last_url"] = judge_url
        j_ok, j_models, _ = st.session_state["ollama_status"]

        j1, j2, j3, j4 = st.columns([2.2, 1.5, 1.1, 1.4], vertical_alignment="bottom")
        judge_model = (
            j1.selectbox("Judge model (Ollama)", j_models, key="judge_model_select")
            if (j_ok and j_models)
            else None
        )
        if judge_model is None:
            j1.info("Start Ollama (`ollama serve`) and click Refresh.")
        slider_max = max(10, min(500, n_cand if n_cand >= 10 else 10))
        slider_default = min(100, slider_max)
        max_judge_turns = j2.slider(
            f"Max turns to judge ({n_cand} flagged)",
            min_value=1,
            max_value=slider_max,
            value=slider_default,
            key="judge_max_turns",
            disabled=n_cand == 0,
        )
        refresh_judge = j3.button("Refresh", key="judge_refresh", use_container_width=True)
        run_judge_btn = j4.button(
            "Run LLM Judge",
            type="primary",
            use_container_width=True,
            disabled=(judge_model is None or n_cand == 0),
        )

        if refresh_judge:
            st.session_state["ollama_status"] = list_ollama_models(judge_url)
            st.rerun()

        if run_judge_btn and judge_model:
            pbar = st.progress(0.0, text=f"Judging ambiguous turns with {judge_model}...")

            def _on_progress(done: int, total: int) -> None:
                pbar.progress(done / max(1, total), text=f"Judged {done}/{total} turns with {judge_model}...")

            refined_turns, j_stats = run_llm_cascade_judge(
                scored_turns,
                model=judge_model,
                glossary=active_glossary,
                base_url=judge_url,
                max_turns=max_judge_turns,
                progress_cb=_on_progress,
            )
            pbar.empty()
            updated_metrics = compute_dynamics(messages_df, refined_turns, emotion_labels)
            st.session_state["results"] = (messages_df, refined_turns, updated_metrics)
            st.session_state["session_index"] = build_session_index(messages_df, refined_turns)
            st.session_state["judge_stats"] = j_stats
            if save_runs:
                j_tag = f"{run_tag}_llm" if run_tag.strip() else f"llm_{judge_model.split(':')[0]}"
                rec, run_folder, cmp_graph = save_run_snapshot(
                    messages_df,
                    refined_turns,
                    updated_metrics,
                    stage="roberta_llm_judge",
                    tag=j_tag,
                    normalize=normalize_slang,
                    fast=fast_mode,
                    anonymize=anonymize,
                    judge_stats=j_stats,
                )
                st.session_state["current_run_id"] = rec["run_id"]
                st.session_state["last_saved_folder"] = str(run_folder)
                st.session_state["last_saved_graph"] = str(cmp_graph) if cmp_graph else ""
            st.rerun()

        if "judge_stats" in st.session_state:
            js = st.session_state["judge_stats"]
            emo_flips = js.get("emotion_flipped_count", 0)
            st.success(
                f"Refined with **{js['model']}**: judged **{js['judged_count']}/{js['candidate_count']}** "
                f"turns · flipped **{js['flipped_count']}** sentiment labels (**{js['flip_rate_pct']:.1f}%**) "
                f"· recalibrated **{emo_flips}** emotions · all charts updated."
            )

        st.divider()
        st.subheader("Turn Prediction Browser")
        has_roberta = "sent_score" in scored_turns.columns and "sent_label" in scored_turns.columns
        has_llm = "llm_judged" in scored_turns.columns and bool(scored_turns["llm_judged"].any())
        emo_cols = [
            c for c in scored_turns.columns
            if c.startswith("emo_") and c != "emo_neutral"
        ]

        view_options = ["Most Positive", "Most Negative", "Contains Emoji"]
        if has_llm:
            view_options.insert(0, "LLM Judge Overrides")
        if has_roberta:
            view_options.insert(2 if not has_llm else 3, "Biggest VADER vs. RoBERTa Disagreements")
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

        if view_mode == "LLM Judge Overrides" and has_llm:
            work = work[work["llm_judged"] == True]  # noqa: E712
            if has_roberta:
                work = work.assign(
                    flipped=(work["llm_label"].astype(str) != work["sent_label"].astype(str))
                ).sort_values(["flipped", "timestamp"], ascending=[False, True])
        elif view_mode == "Most Positive":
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

        if view_mode == "LLM Judge Overrides" and has_llm:
            display_cols = [
                "timestamp",
                "sender",
                "text",
                "cascade_reason",
                "sent_label",
                "sent_score",
                "llm_label",
                "llm_score",
                "llm_emotion",
                "llm_reason",
            ]
        else:
            display_cols = [
                "timestamp",
                "sender",
                "text",
                "sentiment_label",
                "sentiment_score",
                "vader_label",
                "vader_compound",
            ]
            if has_llm:
                display_cols.extend(["llm_judged", "llm_reason"])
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

        a1, a2, a3 = st.columns([1.2, 2.2, 1.4], vertical_alignment="bottom")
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
            raw_rob_pred = str(r["sent_label"]).lower() if has_roberta else primary_pred
            graded_rows.append(
                {
                    "text": str(r["text"]),
                    "human": human_low,
                    "primary_pred": primary_pred,
                    "primary_score": round(float(r["sentiment_score"]), 3),
                    "raw_roberta_pred": raw_rob_pred,
                    "vader_pred": vader_pred,
                    "vader_score": round(float(r["vader_compound"]), 3),
                    "primary_ok": human_low == primary_pred,
                    "raw_roberta_ok": human_low == raw_rob_pred,
                    "vader_ok": human_low == vader_pred,
                }
            )

        if graded_rows:
            gdf = pd.DataFrame(graded_rows)
            if has_llm and has_roberta:
                primary_name = "RoBERTa + LLM"
            elif has_roberta:
                primary_name = "RoBERTa"
            else:
                primary_name = "VADER"
            primary_acc = 100.0 * float(gdf["primary_ok"].mean())
            raw_rob_acc = 100.0 * float(gdf["raw_roberta_ok"].mean())
            vader_acc = 100.0 * float(gdf["vader_ok"].mean())

            cols = st.columns(4 if (has_llm and has_roberta) else 3)
            cols[0].metric("Graded Turns", f"{len(gdf)} / {len(sample_indices)}")
            cols[1].metric(
                f"{primary_name} Accuracy",
                f"{primary_acc:.1f}%",
                f"{int(gdf['primary_ok'].sum())}/{len(gdf)} exact",
            )
            if has_llm and has_roberta:
                cols[2].metric(
                    "Raw RoBERTa Accuracy",
                    f"{raw_rob_acc:.1f}%",
                    f"{int(gdf['raw_roberta_ok'].sum())}/{len(gdf)} exact",
                )
                cols[3].metric(
                    "VADER Baseline Accuracy",
                    f"{vader_acc:.1f}%",
                    f"{int(gdf['vader_ok'].sum())}/{len(gdf)} exact",
                )
            elif has_roberta:
                cols[2].metric(
                    "VADER Baseline Accuracy",
                    f"{vader_acc:.1f}%",
                    f"{int(gdf['vader_ok'].sum())}/{len(gdf)} exact",
                )

            cur_run_id = st.session_state.get("current_run_id")
            if cur_run_id and st.button(
                "Save Audit Score to Run History",
                key="save_audit_to_run",
            ):
                update_run_audit_accuracy(
                    run_id=cur_run_id,
                    graded_count=len(gdf),
                    primary_acc_pct=primary_acc,
                    roberta_acc_pct=raw_rob_acc if has_roberta else None,
                    vader_acc_pct=vader_acc,
                )
                st.success(f"Saved audit accuracy to run `{cur_run_id}` and refreshed `run_comparison.png`.")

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
    st.subheader("Ask the Model")

    r1, r2, r3, r4 = st.columns([2.6, 1.1, 1.3, 1.0], vertical_alignment="bottom")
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
        ollama_msgs = build_chat_messages(
            ctx_text, prior_history, active_prompt, glossary=active_glossary
        )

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

# ---------------------------------------------------------------------------
# Tab 8: Run History (Local Comparison Graph)
# ---------------------------------------------------------------------------
with tab_hist:
    st.subheader("Run History")
    records = load_run_history(DEFAULT_RUNS_DIR)
    graph_file = DEFAULT_RUNS_DIR / "run_comparison.png"

    h1, h2 = st.columns([3.5, 1.2], vertical_alignment="bottom")
    h1.caption(
        f"Saved locally (gitignored) in `{DEFAULT_RUNS_DIR}` · "
        f"Comparison graph: `{graph_file.name}`"
    )
    if h2.button("Clear Run History", use_container_width=True, disabled=not records):
        clear_run_history(DEFAULT_RUNS_DIR)
        st.session_state.pop("current_run_id", None)
        st.rerun()

    if not records:
        st.info(
            "No runs logged yet. Keep **Save runs & comparison graph locally** checked in the sidebar "
            "and click **Run Analysis** (or **Run LLM Judge**) to start tracking changes across runs."
        )
    else:
        st.pyplot(make_run_comparison_fig(records), use_container_width=True)
        hist_df = pd.DataFrame(records)
        show_cols = [
            "run_id",
            "timestamp",
            "tag",
            "stage",
            "normalize_slang",
            "overall_mean_sentiment",
            "positive_pct",
            "neutral_pct",
            "negative_pct",
            "mirroring_r",
            "llm_judged",
            "llm_flipped",
            "audit_primary_acc_pct",
        ]
        avail = [c for c in show_cols if c in hist_df.columns]
        st.dataframe(hist_df[avail], use_container_width=True, hide_index=True)
