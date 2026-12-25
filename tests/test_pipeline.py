"""Tests for the analyzer pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyzer.cli import main as cli_main
from analyzer.dynamics import compute_dynamics
from analyzer.nuance import (
    format_glossary_for_prompt,
    load_glossary,
    normalize_text_for_scoring,
    run_llm_cascade_judge,
    select_cascade_candidates,
)
from analyzer.parser import load_chat, parse_csv, parse_html, parse_txt
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.rag import (
    build_chat_messages,
    build_session_index,
    format_metrics_brief,
    retrieve_context,
)
from analyzer.sentiment import score_turns
from analyzer.tracker import (
    load_run_history,
    save_run_snapshot,
    update_run_audit_accuracy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_TXT = REPO_ROOT / "data" / "sample" / "demo_chat.txt"


def test_parse_demo_txt_types_and_metadata() -> None:
    df = parse_txt(DEMO_TXT)
    assert len(df) >= 350
    assert list(df.columns) == [
        "timestamp",
        "sender",
        "text",
        "msg_type",
        "media_type",
        "has_link",
        "reactions",
        "reaction_count",
        "word_count",
        "char_count",
        "emoji_count",
    ]
    assert df["timestamp"].is_monotonic_increasing
    types = set(df["msg_type"].unique())
    assert {"text", "media", "shared_link", "system", "empty"}.issubset(types)
    assert df["reaction_count"].sum() > 0
    assert df["emoji_count"].sum() > 0
    assert (df["text"].str.contains("\n")).any(), "Expected multiline text messages"
    assert (df["msg_type"] == "media").sum() >= 3
    # Reactions with timestamps containing commas must not be split inside parentheses
    for r_list in df["reactions"]:
        for entry in r_list:
            assert entry.count("(") == entry.count(")"), f"Broken reaction entry: {entry}"


def test_parse_html_chronological_and_entities(tmp_path: Path) -> None:
    html = """
    <html><body><main>
      <div class="pam">
        <h2>Sam</h2>
        <div><div><div></div><div>We shipped it &amp; it&#039;s live 🚀</div><div></div><div></div><div><ul><li><span>❤️Alex (Jan 05, 2026 9:15 am)</span></li></ul></div></div></div>
        <div>Jan 05, 2026 9:14 am</div>
      </div>
      <div class="pam">
        <h2>Alex</h2>
        <div><div><div></div><div></div><div></div><div></div><div><img src="chat_1/photos/test.jpg"/></div></div></div>
        <div>Jan 05, 2026 9:11 am</div>
      </div>
      <div class="pam">
        <h2>Alex</h2>
        <div><div><div></div><div>Morning! Ready to test?</div><div></div><div></div></div></div>
        <div>Jan 05, 2026 9:10 am</div>
      </div>
    </main></body></html>
    """
    html_file = tmp_path / "message_1.html"
    html_file.write_text(html, encoding="utf-8")

    df = parse_html(html_file)
    assert len(df) == 3
    assert df["timestamp"].is_monotonic_increasing
    assert df.loc[0, "text"] == "Morning! Ready to test?"
    assert df.loc[1, "msg_type"] == "media"
    assert df.loc[1, "media_type"] == "photo"
    assert df.loc[2, "text"] == "We shipped it & it's live 🚀"
    assert df.loc[2, "reaction_count"] == 1
    assert df.loc[2, "emoji_count"] == 1


def test_parse_csv_loader(tmp_path: Path) -> None:
    csv_file = tmp_path / "chat.csv"
    csv_file.write_text(
        "timestamp,sender,text\n"
        "2026-01-01 10:00,Alex,Hello world!\n"
        "2026-01-01 10:02,Sam,Check https://example.com\n",
        encoding="utf-8",
    )
    df = load_chat(csv_file)
    assert len(df) == 2
    assert bool(df.loc[1, "has_link"]) is True
    assert df.equals(parse_csv(csv_file))


def test_anonymize_scrubs_senders_and_reactions() -> None:
    df = parse_txt(DEMO_TXT)
    orig_speakers = set(df["sender"].unique())
    anon, mapping = anonymize_dataframe(df)

    assert set(mapping.keys()) == orig_speakers
    assert set(anon["sender"].unique()) == {"Speaker A", "Speaker B"}
    for r_list in anon["reactions"]:
        for entry in r_list:
            for orig in orig_speakers:
                assert orig not in entry, f"Leaked original name '{orig}' in '{entry}'"


def test_assign_sessions_and_turns_merging() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-01-01 09:00",
                    "2026-01-01 09:01",
                    "2026-01-01 09:10",
                    "2026-01-01 14:00",
                ]
            ),
            "sender": ["Alex", "Alex", "Sam", "Sam"],
            "text": ["First", "Second", "Nice!", "Afternoon ping"],
            "msg_type": ["text", "text", "text", "text"],
            "media_type": [None, None, None, None],
            "has_link": [False, False, False, False],
            "reactions": [[], [], [], []],
            "reaction_count": [0, 0, 0, 0],
            "word_count": [1, 1, 1, 2],
            "char_count": [5, 6, 5, 14],
            "emoji_count": [0, 0, 0, 0],
        }
    )
    msgs, turns = assign_sessions_and_turns(df, session_gap_minutes=180, turn_gap_minutes=2)
    assert msgs["session_id"].tolist() == [0, 0, 0, 1]
    assert msgs["is_session_start"].tolist() == [True, False, False, True]
    assert msgs["is_reply"].tolist() == [False, False, True, False]
    assert msgs.loc[2, "reply_latency_min"] == 9.0
    assert len(turns) == 3
    assert turns.loc[0, "text"] == "First\nSecond"
    assert turns.loc[0, "msg_count"] == 2


def test_cli_end_to_end_fast_mode(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cli_main(
        [
            "run",
            "--input",
            str(DEMO_TXT),
            "--output",
            str(out_dir),
            "--anonymize",
            "--fast",
        ]
    )
    for expected in [
        "01_sentiment_timeline.png",
        "02_emotion_breakdown.png",
        "03_activity_heatmap.png",
        "04_conversational_dynamics.png",
        "metrics.json",
        "summary.md",
        "turns_scored.csv",
    ]:
        assert (out_dir / expected).exists(), f"Missing output: {expected}"

    summary = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Speaker A" in summary
    assert "Speaker B" in summary
    assert "Alex" not in summary
    assert "Sam" not in summary


def test_rag_session_index_and_retrieval() -> None:
    df = parse_txt(DEMO_TXT)
    messages_df, turns_df = assign_sessions_and_turns(df)
    scored_turns, emotion_labels = score_turns(turns_df, fast=True)
    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)

    docs = build_session_index(messages_df, scored_turns)
    assert len(docs) == int(messages_df["session_id"].nunique())
    assert all(d["tokens"] for d in docs)

    ctx_kw, sel_kw = retrieve_context("sourdough loaf", docs, scored_turns, metrics, top_k=3)
    assert "AGGREGATE CHAT METRICS" in ctx_kw
    assert any("sourdough" in d["transcript"].lower() for d in sel_kw)

    ctx_feb, sel_feb = retrieve_context("what happened in February?", docs, scored_turns, metrics, top_k=4)
    assert ctx_feb
    assert any(d["month_num"] == 2 for d in sel_feb)

    _, sel_dip = retrieve_context("Why did sentiment dip?", docs, scored_turns, metrics, top_k=3)
    min_overall = min(d["mean_sentiment"] for d in docs)
    assert any(d["mean_sentiment"] == min_overall for d in sel_dip)


def test_rag_disagreement_retrieval() -> None:
    df = parse_txt(DEMO_TXT)
    messages_df, turns_df = assign_sessions_and_turns(df)
    scored_turns, emotion_labels = score_turns(turns_df, fast=True)
    # Simulate transformer sentiment columns disagreeing with VADER
    scored_turns["sent_score"] = -scored_turns["vader_compound"]
    scored_turns["sent_label"] = scored_turns["vader_label"].map(
        {"positive": "negative", "negative": "positive", "neutral": "neutral"}
    )
    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)
    docs = build_session_index(messages_df, scored_turns)

    ctx, _ = retrieve_context(
        "Show sarcasm disagreements between VADER and RoBERTa",
        docs,
        scored_turns,
        metrics,
        top_k=4,
    )
    assert "LARGEST VADER vs ROBERTA DISAGREEMENT TURNS" in ctx


def test_metrics_brief_and_chat_messages() -> None:
    df = parse_txt(DEMO_TXT)
    messages_df, turns_df = assign_sessions_and_turns(df)
    scored_turns, emotion_labels = score_turns(turns_df, fast=True)
    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)

    brief = format_metrics_brief(metrics)
    assert "AGGREGATE CHAT METRICS" in brief
    assert "Alex" in brief and "Sam" in brief

    history = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
    ]
    msgs = build_chat_messages(brief, history, "Summarize the tone.")
    assert msgs[0]["role"] == "system"
    assert "AGGREGATE CHAT METRICS" in msgs[0]["content"]
    assert msgs[-1] == {"role": "user", "content": "Summarize the tone."}
    assert len(msgs) == 4


def test_level1_normalization_preserves_context_dependent_emojis() -> None:
    gl = load_glossary(
        extra_nuance_notes={"insideword": "playful inside joke between friends"}
    )
    norm_map = gl["normalizations"]
    # Unambiguous shorthand expands cleanly without mangling substrings
    assert normalize_text_for_scoring("ngl u r awesome rn icl", norm_map) == (
        "honestly you are awesome right now honestly"
    )
    # Context-dependent emojis and 'na'/'tf' must NOT be blindly rewritten
    assert normalize_text_for_scoring("na tf 😭😭 💀", norm_map) == "na tf 😭😭 💀"
    # Whole-word boundary check: 'u' inside 'running' must not change
    assert normalize_text_for_scoring("running around", norm_map) == "running around"
    # Custom nuance notes flow into prompt guide and cascade triggers
    prompt_block = format_glossary_for_prompt(gl)
    assert "insideword" in prompt_block
    assert "insideword" in gl["ambiguous_slang"]


def test_level3_cascade_selection_and_mocked_judge() -> None:
    gl = load_glossary()
    turns = pd.DataFrame(
        {
            "turn_id": [0, 1, 2, 3],
            "session_id": [0, 0, 0, 0],
            "sender": ["Alex", "Sam", "Alex", "Sam"],
            "timestamp": pd.to_datetime(
                [
                    "2026-01-05 10:00",
                    "2026-01-05 10:01",
                    "2026-01-05 10:02",
                    "2026-01-05 10:03",
                ]
            ),
            "text": [
                "did you just push straight to main?",
                "na lmao 😭😭",
                "okay good, meeting at 3?",
                "yep see you then",
            ],
            "vader_compound": [0.0, -0.4, 0.44, 0.0],
            "vader_label": ["neutral", "negative", "positive", "neutral"],
            "sent_score": [0.02, -0.65, 0.55, 0.10],
            "sent_label": ["neutral", "negative", "positive", "neutral"],
            "sentiment_score": [0.02, -0.65, 0.55, 0.10],
            "sentiment_label": ["neutral", "negative", "positive", "neutral"],
        }
    )

    cands = select_cascade_candidates(turns, glossary=gl, max_turns=10)
    assert list(cands["turn_index"]) == [1]
    assert "ambiguous_emoji" in cands.loc[0, "cascade_reason"]
    assert "nuance_slang" in cands.loc[0, "cascade_reason"]

    seen_prompts: list[str] = []

    def fake_judge(model: str, sys_p: str, usr_p: str, url: str) -> str:
        seen_prompts.append(usr_p)
        assert "😭😭" in usr_p or "😭" in sys_p
        return '{"label": "positive", "score": 0.72, "reason": "Playful laughing denial in context."}'

    refined, stats = run_llm_cascade_judge(
        turns, model="mock-llm", glossary=gl, max_turns=10, query_fn=fake_judge
    )
    assert stats["judged_count"] == 1
    assert stats["flipped_count"] == 1
    assert stats["failed_count"] == 0
    # Context before/after target turn was provided to the judge
    assert "did you just push straight to main?" in seen_prompts[0]
    assert "okay good, meeting at 3?" in seen_prompts[0]
    # Primary sentiment updated while raw RoBERTa columns stay untouched
    assert bool(refined.loc[1, "llm_judged"]) is True
    assert refined.loc[1, "sentiment_label"] == "positive"
    assert refined.loc[1, "sentiment_score"] == 0.72
    assert refined.loc[1, "sent_label"] == "negative"
    assert refined.loc[1, "sent_score"] == -0.65
    # Unflagged turns remain untouched
    assert bool(refined.loc[0, "llm_judged"]) is False


def test_run_tracker_and_comparison_graph(tmp_path: Path) -> None:
    df = parse_txt(DEMO_TXT)
    messages_df, turns_df = assign_sessions_and_turns(df)
    scored_turns, emotion_labels = score_turns(turns_df, fast=True)
    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)

    runs_dir = tmp_path / "runs"
    rec1, folder1, graph1 = save_run_snapshot(
        messages_df,
        scored_turns,
        metrics,
        stage="vader_fast",
        tag="baseline",
        fast=True,
        runs_dir=runs_dir,
    )
    assert folder1.exists()
    assert (folder1 / "01_sentiment_timeline.png").exists()
    assert graph1 is not None and graph1.exists()

    rec2, folder2, graph2 = save_run_snapshot(
        messages_df,
        scored_turns,
        metrics,
        stage="roberta_llm_judge",
        tag="after_judge",
        judge_stats={"model": "gemma3:12b", "judged_count": 20, "flipped_count": 7, "flip_rate_pct": 35.0},
        runs_dir=runs_dir,
    )
    assert folder2.exists()
    assert graph2 is not None and graph2.exists()

    graph3 = update_run_audit_accuracy(
        rec2["run_id"],
        graded_count=15,
        primary_acc_pct=93.3,
        roberta_acc_pct=80.0,
        vader_acc_pct=66.7,
        runs_dir=runs_dir,
    )
    assert graph3 is not None and graph3.exists()

    history = load_run_history(runs_dir)
    assert len(history) == 2
    assert history[0]["tag"] == "baseline"
    assert history[1]["llm_flipped"] == 7
    assert history[1]["audit_primary_acc_pct"] == 93.3


def test_emotion_conflict_trigger_calibration_and_rag_threshold() -> None:
    gl = load_glossary()
    turns = pd.DataFrame(
        {
            "turn_id": [0, 1],
            "session_id": [0, 0],
            "sender": ["Alex", "Sam"],
            "timestamp": pd.to_datetime(["2026-01-05 10:00", "2026-01-05 10:01"]),
            "text": [
                "I beat your high score by 2 points!",
                "oh I hate you so much right now",
            ],
            "vader_compound": [0.40, 0.57],
            "vader_label": ["positive", "positive"],
            "sent_score": [0.55, 0.63],
            "sent_label": ["positive", "positive"],
            "sentiment_score": [0.55, 0.63],
            "sentiment_label": ["positive", "positive"],
            "top_emotion": ["neutral", "anger"],
            "top_emotion_score": [0.85, 0.45],
            "top_non_neutral_emotion": ["admiration", "anger"],
            "top_non_neutral_score": [0.08, 0.45],
            "emo_neutral": [0.85, 0.40],
            "emo_admiration": [0.08, 0.02],
            "emo_anger": [0.01, 0.45],
            "emo_amusement": [0.05, 0.12],
        }
    )

    # Weak emotion (<0.20) on turn 0 must be suppressed in RAG transcript; turn 1 (>=0.20) shown
    docs_before = build_session_index(pd.DataFrame(), turns)
    tr_before = docs_before[0]["transcript"]
    assert "emo=admiration" not in tr_before
    assert "emo=anger" in tr_before

    # Turn 1 has [sent=+0.63, emo=anger(0.45)] -> triggers sentiment_emotion_conflict
    cands = select_cascade_candidates(turns, glossary=gl, max_turns=10)
    assert list(cands["turn_index"]) == [1]
    assert "sentiment_emotion_conflict" in cands.loc[0, "cascade_reason"]

    def fake_judge(model: str, sys_p: str, usr_p: str, url: str) -> str:
        assert "GoEmotions guess: anger" in usr_p
        return (
            '{"label": "positive", "score": 0.78, "emotion": "amusement", '
            '"reason": "Playful mock anger banter after friendly competition."}'
        )

    refined, stats = run_llm_cascade_judge(
        turns, model="mock-llm", glossary=gl, max_turns=10, query_fn=fake_judge
    )
    assert stats["judged_count"] == 1
    assert stats["emotion_flipped_count"] == 1
    assert refined.loc[1, "llm_emotion"] == "amusement"
    assert refined.loc[1, "top_non_neutral_emotion"] == "amusement"
    assert float(refined.loc[1, "emo_amusement"]) >= 0.75
    assert float(refined.loc[1, "emo_anger"]) < 0.10

    # After calibration, RAG transcript shows emo=amusement instead of emo=anger
    docs_after = build_session_index(pd.DataFrame(), refined)
    tr_after = docs_after[0]["transcript"]
    assert "emo=amusement" in tr_after
    assert "emo=anger" not in tr_after
