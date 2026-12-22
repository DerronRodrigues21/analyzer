"""Preprocessing: speaker anonymization, session splitting, and burst-turn merging."""

from __future__ import annotations

import string

import numpy as np
import pandas as pd


def _speaker_label(index: int) -> str:
    if index < len(string.ascii_uppercase):
        return f"Speaker {string.ascii_uppercase[index]}"
    return f"Speaker {index + 1}"


def anonymize_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Replace speaker names with Speaker A, Speaker B, ... in senders and reactions."""
    anon = df.copy()
    ordered_speakers = list(dict.fromkeys(anon["sender"].dropna().astype(str)))
    mapping = {name: _speaker_label(idx) for idx, name in enumerate(ordered_speakers)}

    anon["sender"] = anon["sender"].map(mapping).fillna(anon["sender"])

    # Replace longest names first to avoid partial substring collisions in reaction strings
    names_by_len = sorted(mapping.keys(), key=len, reverse=True)

    def _scrub_reactions(items: object) -> list[str]:
        if not isinstance(items, list):
            return []
        cleaned: list[str] = []
        for entry in items:
            s = str(entry)
            for orig in names_by_len:
                if orig and orig in s:
                    s = s.replace(orig, mapping[orig])
            cleaned.append(s)
        return cleaned

    if "reactions" in anon.columns:
        anon["reactions"] = anon["reactions"].apply(_scrub_reactions)

    return anon, mapping


def assign_sessions_and_turns(
    df: pd.DataFrame,
    session_gap_minutes: int = 180,
    turn_gap_minutes: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Segment messages into sessions and merge rapid-fire text bursts into turns."""
    messages = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True).copy()

    if messages.empty:
        messages["gap_minutes"] = pd.Series(dtype=float)
        messages["session_id"] = pd.Series(dtype="int64")
        messages["is_session_start"] = pd.Series(dtype=bool)
        messages["is_reply"] = pd.Series(dtype=bool)
        messages["reply_latency_min"] = pd.Series(dtype=float)
        messages["turn_id"] = pd.Series(dtype="Int64")
        turns_empty = pd.DataFrame(
            columns=[
                "turn_id",
                "session_id",
                "sender",
                "timestamp",
                "end_timestamp",
                "text",
                "msg_count",
                "word_count",
                "emoji_count",
                "reaction_count",
            ]
        )
        return messages, turns_empty

    time_diffs = messages["timestamp"].diff().dt.total_seconds() / 60.0
    messages["gap_minutes"] = time_diffs

    is_session_start = messages["gap_minutes"].isna() | (
        messages["gap_minutes"] > float(session_gap_minutes)
    )
    messages["is_session_start"] = is_session_start
    messages["session_id"] = is_session_start.cumsum() - 1

    prev_sender = messages["sender"].shift(1)
    prev_session = messages["session_id"].shift(1)
    is_reply = (messages["session_id"] == prev_session) & (messages["sender"] != prev_sender)
    messages["is_reply"] = is_reply.fillna(False)
    messages["reply_latency_min"] = np.where(
        messages["is_reply"], messages["gap_minutes"], np.nan
    )

    # Merge consecutive text messages from the same sender within turn_gap_minutes
    turn_ids: list[int | pd.NA] = []
    turn_rows: list[dict] = []
    current_turn: dict | None = None
    next_turn_id = 0
    prev_row_was_mergeable = False

    for row in messages.itertuples(index=False):
        text_stripped = str(row.text).strip() if pd.notna(row.text) else ""
        is_text = row.msg_type == "text" and bool(text_stripped)

        if not is_text:
            turn_ids.append(pd.NA)
            prev_row_was_mergeable = False
            continue

        gap = float(row.gap_minutes) if pd.notna(row.gap_minutes) else float("inf")
        can_merge = (
            prev_row_was_mergeable
            and current_turn is not None
            and row.session_id == current_turn["session_id"]
            and row.sender == current_turn["sender"]
            and gap <= float(turn_gap_minutes)
        )

        if can_merge and current_turn is not None:
            current_turn["texts"].append(text_stripped)
            current_turn["end_timestamp"] = row.timestamp
            current_turn["msg_count"] += 1
            current_turn["word_count"] += int(row.word_count)
            current_turn["emoji_count"] += int(row.emoji_count)
            current_turn["reaction_count"] += int(row.reaction_count)
            turn_ids.append(current_turn["turn_id"])
        else:
            current_turn = {
                "turn_id": next_turn_id,
                "session_id": int(row.session_id),
                "sender": row.sender,
                "timestamp": row.timestamp,
                "end_timestamp": row.timestamp,
                "texts": [text_stripped],
                "msg_count": 1,
                "word_count": int(row.word_count),
                "emoji_count": int(row.emoji_count),
                "reaction_count": int(row.reaction_count),
            }
            turn_rows.append(current_turn)
            turn_ids.append(next_turn_id)
            next_turn_id += 1

        prev_row_was_mergeable = True

    messages["turn_id"] = pd.Series(turn_ids, dtype="Int64")

    formatted_turns = [
        {
            "turn_id": t["turn_id"],
            "session_id": t["session_id"],
            "sender": t["sender"],
            "timestamp": t["timestamp"],
            "end_timestamp": t["end_timestamp"],
            "text": "\n".join(t["texts"]),
            "msg_count": t["msg_count"],
            "word_count": t["word_count"],
            "emoji_count": t["emoji_count"],
            "reaction_count": t["reaction_count"],
        }
        for t in turn_rows
    ]
    turns_df = pd.DataFrame(formatted_turns)
    return messages, turns_df
