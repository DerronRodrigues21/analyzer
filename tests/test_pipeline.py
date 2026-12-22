"""Tests for the analyzer pipeline."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from analyzer.cli import main as cli_main
from analyzer.dynamics import compute_dynamics
from analyzer.parser import load_chat, parse_csv, parse_html, parse_txt
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.rag import (
    build_chat_messages,
    build_session_index,
    format_metrics_brief,
    retrieve_context,
)
from analyzer.sentiment import score_turns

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
