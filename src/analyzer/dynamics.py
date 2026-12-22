"""Conversational dynamics, emotional mirroring, and model comparison metrics."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

WEEKDAY_ORDER = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SENTIMENT_LABELS = ["negative", "neutral", "positive"]


def _safe_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 4)


def compute_dynamics(
    messages_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    emotion_labels: list[str],
) -> dict:
    """Compute aggregate conversational dynamics, timelines, heatmaps, and comparisons."""
    if messages_df.empty:
        return {
            "overview": {"total_messages": 0},
            "speakers": {},
            "initiations": {},
            "latency": {"by_speaker": {}, "trend": []},
            "mirroring": {"speakers": [], "r": None, "p_value": None, "n_sessions": 0, "pairs": []},
            "timeline": {"freq": "W", "records": []},
            "heatmap": {"counts": pd.DataFrame(), "sentiment": pd.DataFrame()},
            "model_comparison": None,
            "emotion_labels": emotion_labels,
        }

    # --- Overview ---
    start_ts = messages_df["timestamp"].min()
    end_ts = messages_df["timestamp"].max()
    span_days = max(1, int((end_ts - start_ts).days) + 1)
    active_days = int(messages_df["timestamp"].dt.date.nunique())
    type_counts = messages_df["msg_type"].value_counts().to_dict()
    speakers_list = list(dict.fromkeys(messages_df["sender"].astype(str)))

    overview = {
        "total_messages": int(len(messages_df)),
        "text_messages": int(type_counts.get("text", 0)),
        "total_turns": int(len(turns_df)),
        "total_sessions": int(messages_df["session_id"].nunique()),
        "active_days": active_days,
        "span_days": span_days,
        "messages_per_active_day": round(len(messages_df) / active_days, 2) if active_days else 0.0,
        "date_start": start_ts.strftime("%Y-%m-%d"),
        "date_end": end_ts.strftime("%Y-%m-%d"),
        "speaker_count": len(speakers_list),
        "speakers": speakers_list,
        "msg_type_counts": {str(k): int(v) for k, v in type_counts.items()},
    }

    # --- Per-speaker stats ---
    non_neutral_emos = [e for e in emotion_labels if e != "neutral"]
    speakers_stats: dict[str, dict] = {}
    total_msgs = len(messages_df)

    for sp in speakers_list:
        sp_msgs = messages_df[messages_df["sender"] == sp]
        sp_text = sp_msgs[sp_msgs["msg_type"] == "text"]
        sp_turns = turns_df[turns_df["sender"] == sp] if not turns_df.empty else pd.DataFrame()

        msg_count = int(len(sp_msgs))
        text_count = int(len(sp_text))
        total_emojis = int(sp_text["emoji_count"].sum()) if text_count else 0

        pos_pct = neu_pct = neg_pct = 0.0
        mean_sent = mean_vader = None
        top_emotions: dict[str, float] = {}
        all_emotions: dict[str, float] = {}

        if not sp_turns.empty:
            mean_sent = _safe_float(sp_turns["sentiment_score"].mean())
            mean_vader = _safe_float(sp_turns["vader_compound"].mean())
            label_dist = sp_turns["sentiment_label"].value_counts(normalize=True) * 100.0
            pos_pct = round(float(label_dist.get("positive", 0.0)), 1)
            neu_pct = round(float(label_dist.get("neutral", 0.0)), 1)
            neg_pct = round(float(label_dist.get("negative", 0.0)), 1)

            if non_neutral_emos:
                emo_means = {
                    e: float(sp_turns[f"emo_{e}"].mean())
                    for e in non_neutral_emos
                    if f"emo_{e}" in sp_turns.columns
                }
                sorted_emos = sorted(emo_means.items(), key=lambda x: x[1], reverse=True)
                all_emotions = {k: round(v, 4) for k, v in sorted_emos}
                top_emotions = {k: round(v, 4) for k, v in sorted_emos[:8]}

        speakers_stats[sp] = {
            "message_count": msg_count,
            "message_share_pct": round(100.0 * msg_count / total_msgs, 1) if total_msgs else 0.0,
            "text_count": text_count,
            "turn_count": int(len(sp_turns)),
            "avg_words_per_msg": _safe_float(sp_text["word_count"].mean()) if text_count else 0.0,
            "avg_burst_length": _safe_float(sp_turns["msg_count"].mean()) if not sp_turns.empty else 0.0,
            "emoji_rate_per_100_msgs": round(100.0 * total_emojis / text_count, 1) if text_count else 0.0,
            "total_emojis": total_emojis,
            "reactions_received": int(sp_msgs["reaction_count"].sum()),
            "media_sent": int((sp_msgs["msg_type"] == "media").sum()),
            "shared_links": int((sp_msgs["msg_type"] == "shared_link").sum()),
            "mean_sentiment": mean_sent,
            "mean_vader": mean_vader,
            "positive_pct": pos_pct,
            "neutral_pct": neu_pct,
            "negative_pct": neg_pct,
            "top_emotions": top_emotions,
            "all_emotions": all_emotions,
        }

    # --- Session initiations ---
    starts = messages_df[messages_df["is_session_start"]]
    init_counts = starts["sender"].value_counts()
    total_sessions = int(len(starts))
    initiations = {
        sp: {
            "count": int(init_counts.get(sp, 0)),
            "pct": round(100.0 * int(init_counts.get(sp, 0)) / total_sessions, 1)
            if total_sessions
            else 0.0,
        }
        for sp in speakers_list
    }

    # --- Reply latency ---
    freq = "W" if span_days <= 180 else "M"
    replies = messages_df[messages_df["is_reply"] & messages_df["reply_latency_min"].notna()].copy()
    latency_by_speaker: dict[str, dict] = {}
    for sp in speakers_list:
        vals = replies.loc[replies["sender"] == sp, "reply_latency_min"].dropna()
        if vals.empty:
            latency_by_speaker[sp] = {"count": 0, "median_min": None, "p25_min": None, "p75_min": None}
        else:
            latency_by_speaker[sp] = {
                "count": int(len(vals)),
                "median_min": _safe_float(vals.median()),
                "p25_min": _safe_float(vals.quantile(0.25)),
                "p75_min": _safe_float(vals.quantile(0.75)),
            }

    latency_trend: list[dict] = []
    if not replies.empty:
        replies["period"] = replies["timestamp"].dt.to_period(freq).dt.start_time
        for (period, sp), grp in replies.groupby(["period", "sender"]):
            latency_trend.append(
                {
                    "period": period.strftime("%Y-%m-%d"),
                    "sender": str(sp),
                    "median_min": _safe_float(grp["reply_latency_min"].median()),
                    "count": int(len(grp)),
                }
            )

    # --- Emotional mirroring (top 2 speakers, session-level correlation) ---
    mirroring: dict = {
        "speakers": [],
        "r": None,
        "p_value": None,
        "n_sessions": 0,
        "pairs": [],
    }
    if not turns_df.empty and len(speakers_list) >= 2:
        top2 = sorted(
            speakers_list,
            key=lambda s: speakers_stats[s]["turn_count"],
            reverse=True,
        )[:2]
        sp_a, sp_b = top2[0], top2[1]
        sess_means = (
            turns_df[turns_df["sender"].isin(top2)]
            .groupby(["session_id", "sender"])["sentiment_score"]
            .mean()
            .unstack()
            .dropna()
        )
        mirroring["speakers"] = [sp_a, sp_b]
        mirroring["n_sessions"] = int(len(sess_means))
        if len(sess_means) >= 2:
            a_vals = sess_means[sp_a].to_numpy(dtype=float)
            b_vals = sess_means[sp_b].to_numpy(dtype=float)
            if np.std(a_vals) > 0 and np.std(b_vals) > 0:
                r_val, p_val = stats.pearsonr(a_vals, b_vals)
                mirroring["r"] = _safe_float(r_val)
                mirroring["p_value"] = _safe_float(p_val)
            mirroring["pairs"] = [
                [round(float(a), 4), round(float(b), 4)] for a, b in zip(a_vals, b_vals)
            ]

    # --- Timeline (volume + sentiment) ---
    msg_tmp = messages_df.copy()
    msg_tmp["period"] = msg_tmp["timestamp"].dt.to_period(freq).dt.start_time
    vol_by_period = msg_tmp.groupby("period").size().rename("volume")

    timeline_df = vol_by_period.to_frame()
    if not turns_df.empty:
        t_tmp = turns_df.copy()
        t_tmp["period"] = t_tmp["timestamp"].dt.to_period(freq).dt.start_time
        overall_sent = t_tmp.groupby("period")["sentiment_score"].mean().rename("overall_sentiment")
        timeline_df = timeline_df.join(overall_sent, how="left")
        for sp in speakers_list:
            sp_sent = (
                t_tmp[t_tmp["sender"] == sp]
                .groupby("period")["sentiment_score"]
                .mean()
                .rename(f"sent_{sp}")
            )
            timeline_df = timeline_df.join(sp_sent, how="left")

    timeline_records: list[dict] = []
    for period, row in timeline_df.sort_index().iterrows():
        rec = {
            "period": period.strftime("%Y-%m-%d"),
            "volume": int(row["volume"]),
            "overall_sentiment": _safe_float(row.get("overall_sentiment")),
            "by_speaker": {
                sp: _safe_float(row.get(f"sent_{sp}")) for sp in speakers_list
            },
        }
        timeline_records.append(rec)

    # --- Heatmaps (7 weekdays x 24 hours) ---
    hm_msgs = messages_df.copy()
    hm_msgs["weekday"] = hm_msgs["timestamp"].dt.day_name().str[:3]
    hm_msgs["hour"] = hm_msgs["timestamp"].dt.hour
    counts_hm = (
        hm_msgs.pivot_table(
            index="weekday", columns="hour", values="sender", aggfunc="count", fill_value=0
        )
        .reindex(index=WEEKDAY_ORDER, columns=range(24), fill_value=0)
    )

    if not turns_df.empty:
        hm_turns = turns_df.copy()
        hm_turns["weekday"] = hm_turns["timestamp"].dt.day_name().str[:3]
        hm_turns["hour"] = hm_turns["timestamp"].dt.hour
        sent_hm = (
            hm_turns.pivot_table(
                index="weekday", columns="hour", values="sentiment_score", aggfunc="mean"
            )
            .reindex(index=WEEKDAY_ORDER, columns=range(24))
        )
    else:
        sent_hm = pd.DataFrame(index=WEEKDAY_ORDER, columns=range(24), dtype=float)

    # --- VADER vs RoBERTa model comparison ---
    model_comparison: dict | None = None
    if (
        not turns_df.empty
        and "sent_score" in turns_df.columns
        and "sent_label" in turns_df.columns
    ):
        v_score = turns_df["vader_compound"].to_numpy(dtype=float)
        r_score = turns_df["sent_score"].to_numpy(dtype=float)
        v_lbl = turns_df["vader_label"].astype(str)
        r_lbl = turns_df["sent_label"].astype(str)

        agreement_pct = round(100.0 * float((v_lbl == r_lbl).mean()), 1)
        r_corr = None
        if len(v_score) >= 2 and np.std(v_score) > 0 and np.std(r_score) > 0:
            r_corr = _safe_float(stats.pearsonr(v_score, r_score)[0])

        cm = pd.crosstab(v_lbl, r_lbl).reindex(
            index=SENTIMENT_LABELS, columns=SENTIMENT_LABELS, fill_value=0
        )
        disagree_mask = v_lbl != r_lbl
        emoji_disagree = int((disagree_mask & (turns_df["emoji_count"] > 0)).sum())

        model_comparison = {
            "n_turns": int(len(turns_df)),
            "label_agreement_pct": agreement_pct,
            "pearson_r": r_corr,
            "disagreement_count": int(disagree_mask.sum()),
            "emoji_disagreement_count": emoji_disagree,
            "confusion_matrix": {
                row_lbl: {col_lbl: int(cm.loc[row_lbl, col_lbl]) for col_lbl in SENTIMENT_LABELS}
                for row_lbl in SENTIMENT_LABELS
            },
        }

    # --- Overall top emotions (aggregate) ---
    overall_emotions: dict[str, float] = {}
    if not turns_df.empty and non_neutral_emos:
        emo_means = {
            e: float(turns_df[f"emo_{e}"].mean())
            for e in non_neutral_emos
            if f"emo_{e}" in turns_df.columns
        }
        sorted_emos = sorted(emo_means.items(), key=lambda x: x[1], reverse=True)
        overall_emotions = {k: round(v, 4) for k, v in sorted_emos[:10]}

    return {
        "overview": overview,
        "speakers": speakers_stats,
        "initiations": initiations,
        "latency": {"by_speaker": latency_by_speaker, "trend": latency_trend},
        "mirroring": mirroring,
        "timeline": {"freq": freq, "records": timeline_records},
        "heatmap": {"counts": counts_hm, "sentiment": sent_hm},
        "model_comparison": model_comparison,
        "overall_emotions": overall_emotions,
        "emotion_labels": emotion_labels,
    }
