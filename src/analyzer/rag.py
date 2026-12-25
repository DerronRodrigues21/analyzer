"""100% local hybrid RAG retrieval and Ollama chat client (stdlib-only)."""

from __future__ import annotations

import json
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from typing import Iterator

import numpy as np
import pandas as pd

TOKEN_RE = re.compile(r"[a-z0-9']+")
YEAR_RE = re.compile(r"\b(202[0-9]|2030)\b")

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "to", "of", "in", "for", "on", "with", "at", "by", "from", "as", "it",
    "this", "that", "these", "those", "and", "or", "but", "if", "not", "so",
    "what", "when", "where", "why", "how", "who", "did", "does", "do", "we",
    "you", "they", "me", "my", "our", "your", "their", "about", "over", "can",
    "could", "would", "should", "have", "has", "had", "into", "between",
}

MONTH_MAP = {
    "january": 1, "jan": 1,
    "february": 2, "feb": 2,
    "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "may": 5,
    "june": 6, "jun": 6,
    "july": 7, "jul": 7,
    "august": 8, "aug": 8,
    "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10,
    "november": 11, "nov": 11,
    "december": 12, "dec": 12,
}

NEGATIVE_INTENT_WORDS = {
    "dip", "dips", "dipped", "low", "lowest", "negative", "sad", "bad",
    "worst", "slump", "fight", "arguing", "argument", "stressed", "stress",
    "upset", "annoyed", "frustrated", "angry", "tension", "rough", "down",
}

POSITIVE_INTENT_WORDS = {
    "peak", "peaks", "peaked", "high", "highest", "positive", "happy", "best",
    "excited", "warm", "warmest", "great", "celebrate", "funny", "good", "up",
}

DISAGREEMENT_INTENT_WORDS = {
    "disagree", "disagreement", "disagreements", "sarcasm", "sarcastic",
    "irony", "ironic", "emoji", "emojis", "vader", "roberta", "wrong",
    "accurate", "accuracy", "misread", "mislabeled", "mistake", "mistakes",
}

MAX_SESSION_CHARS = 3500


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


def _fmt_ts(ts: pd.Timestamp) -> str:
    hour = ts.strftime("%I").lstrip("0") or "12"
    return f"{ts.strftime('%b %d, %Y')} {hour}:{ts.strftime('%M %p').lower()}"


def list_ollama_models(
    base_url: str = "http://localhost:11434",
    timeout: float = 2.5,
) -> tuple[bool, list[str], str]:
    """Query a local Ollama server for pulled model names."""
    url = f"{base_url.rstrip('/')}/api/tags"
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = sorted(
            str(m.get("name")) for m in payload.get("models", []) if m.get("name")
        )
        return True, models, ""
    except urllib.error.URLError as exc:
        return False, [], f"Could not reach Ollama at {base_url} ({exc.reason})."
    except Exception as exc:  # noqa: BLE001
        return False, [], f"Failed to read models from Ollama: {exc}"


def build_session_index(
    messages_df: pd.DataFrame,  # noqa: ARG001 - kept for API consistency
    scored_turns: pd.DataFrame,
) -> list[dict]:
    """Group scored turns by session_id into searchable documents for local RAG."""
    if scored_turns.empty or "session_id" not in scored_turns.columns:
        return []

    emo_cols = [
        c for c in scored_turns.columns
        if c.startswith("emo_") and c != "emo_neutral"
    ]
    has_roberta = "sent_score" in scored_turns.columns and "sent_label" in scored_turns.columns

    docs: list[dict] = []
    for sess_id, grp in scored_turns.groupby("session_id", sort=True):
        grp = grp.sort_values("timestamp", kind="mergesort")
        start_ts = pd.to_datetime(grp["timestamp"].iloc[0])
        end_ts = pd.to_datetime(grp["timestamp"].iloc[-1])
        speakers = list(dict.fromkeys(grp["sender"].astype(str)))

        sent_vals = grp["sentiment_score"].astype(float)
        vader_vals = grp["vader_compound"].astype(float)
        disagree_count = (
            int((grp["vader_label"].astype(str) != grp["sent_label"].astype(str)).sum())
            if has_roberta
            else 0
        )

        emotion_means: dict[str, float] = {}
        top_emotions: list[str] = []
        if emo_cols:
            emotion_means = {
                c[4:]: round(float(grp[c].astype(float).mean()), 4) for c in emo_cols
            }
            top_emotions = [
                k for k, _ in sorted(
                    emotion_means.items(), key=lambda x: x[1], reverse=True
                )[:3]
            ]

        lines: list[str] = []
        raw_text_parts: list[str] = []
        for row in grp.itertuples(index=False):
            text_clean = str(row.text).replace("\n", " / ").strip()
            raw_text_parts.append(text_clean)
            ts_str = _fmt_ts(pd.to_datetime(row.timestamp))
            tags = [f"sent={float(row.sentiment_score):+.2f}"]
            if has_roberta:
                tags.append(f"vader={float(row.vader_compound):+.2f}")
            llm_emo = getattr(row, "llm_emotion", None)
            nn_emo = getattr(row, "top_non_neutral_emotion", None)
            nn_score = float(getattr(row, "top_non_neutral_score", 0.0) or 0.0)
            if llm_emo:
                if str(llm_emo).lower() != "neutral":
                    tags.append(f"emo={llm_emo}")
            elif nn_emo and nn_score >= 0.20:
                tags.append(f"emo={nn_emo}")
            if bool(getattr(row, "llm_judged", False)):
                tags.append("llm_refined")
            lines.append(f"[{ts_str}] {row.sender}: {text_clean} [{', '.join(tags)}]")

        transcript = "\n".join(lines)
        if len(transcript) > MAX_SESSION_CHARS:
            transcript = transcript[:MAX_SESSION_CHARS].rstrip() + "\n... [session truncated]"

        meta_text = " ".join(
            [
                start_ts.strftime("%B %b %Y").lower(),
                " ".join(speakers).lower(),
                " ".join(top_emotions),
                " ".join(raw_text_parts),
            ]
        )

        docs.append(
            {
                "session_id": int(sess_id),
                "date_start": start_ts.strftime("%Y-%m-%d %H:%M"),
                "date_end": end_ts.strftime("%Y-%m-%d %H:%M"),
                "month_key": start_ts.strftime("%Y-%m"),
                "month_num": int(start_ts.month),
                "month_name": start_ts.strftime("%B").lower(),
                "month_abbr": start_ts.strftime("%b").lower(),
                "year": start_ts.strftime("%Y"),
                "turn_count": int(len(grp)),
                "speakers": speakers,
                "mean_sentiment": round(float(sent_vals.mean()), 4),
                "min_sentiment": round(float(sent_vals.min()), 4),
                "max_sentiment": round(float(sent_vals.max()), 4),
                "mean_vader": round(float(vader_vals.mean()), 4),
                "disagreement_count": disagree_count,
                "emotion_means": emotion_means,
                "top_emotions": top_emotions,
                "transcript": transcript,
                "tokens": _tokenize(meta_text),
            }
        )

    return docs


def format_metrics_brief(metrics: dict) -> str:
    """Create a concise plain-text summary of aggregate metrics for LLM grounding."""
    ov = metrics.get("overview", {})
    if not ov.get("total_messages"):
        return "No aggregate metrics available."

    lines = [
        "=== AGGREGATE CHAT METRICS ===",
        f"Date range: {ov['date_start']} to {ov['date_end']} ({ov['span_days']} days, {ov['active_days']} active days)",
        f"Messages: {ov['total_messages']:,} ({ov['text_messages']:,} text), Turns: {ov['total_turns']:,}, Sessions: {ov['total_sessions']:,}",
        "",
        "Speakers:",
    ]
    for sp in ov.get("speakers", []):
        st = metrics["speakers"][sp]
        init = metrics["initiations"].get(sp, {})
        lat = metrics["latency"]["by_speaker"].get(sp, {})
        med_lat = f"{lat['median_min']:.1f} min" if lat.get("median_min") is not None else "N/A"
        lines.append(
            f"- {sp}: {st['message_count']:,} msgs ({st['message_share_pct']:.1f}%), "
            f"{st['turn_count']:,} turns, mean_sent={st['mean_sentiment']}, "
            f"pos={st['positive_pct']:.1f}%/neu={st['neutral_pct']:.1f}%/neg={st['negative_pct']:.1f}%, "
            f"initiations={init.get('pct', 0.0):.1f}%, median_reply={med_lat}, "
            f"emoji/100={st['emoji_rate_per_100_msgs']:.1f}, reactions_rx={st['reactions_received']}"
        )

    mir = metrics.get("mirroring", {})
    if len(mir.get("speakers", [])) == 2 and mir.get("n_sessions", 0) >= 2:
        lines.append(
            f"\nEmotional mirroring ({mir['speakers'][0]} vs {mir['speakers'][1]}): "
            f"r={mir['r']}, p={mir['p_value']}, n={mir['n_sessions']} paired sessions"
        )

    mc = metrics.get("model_comparison")
    if mc:
        lines.append(
            f"VADER vs Twitter-RoBERTa: agreement={mc['label_agreement_pct']:.1f}%, "
            f"r={mc['pearson_r']}, disagreements={mc['disagreement_count']} "
            f"({mc['emoji_disagreement_count']} with emojis)"
        )

    overall_emos = metrics.get("overall_emotions") or {}
    if overall_emos:
        emo_str = ", ".join(f"{k}={v:.3f}" for k, v in list(overall_emos.items())[:8])
        lines.append(f"Top non-neutral emotions (GoEmotions): {emo_str}")

    tl_records = metrics.get("timeline", {}).get("records", [])
    if tl_records:
        freq_lbl = "Weekly" if metrics["timeline"].get("freq") == "W" else "Monthly"
        lines.append(f"\n{freq_lbl} sentiment timeline:")
        for rec in tl_records:
            lines.append(
                f"  {rec['period']}: vol={rec['volume']}, overall_sent={rec['overall_sentiment']}"
            )

    return "\n".join(lines)


def _bm25_scores(query_tokens: list[str], docs: list[dict], k1: float = 1.5, b: float = 0.75) -> list[float]:
    n_docs = len(docs)
    if n_docs == 0 or not query_tokens:
        return [0.0] * n_docs

    doc_lens = [len(d["tokens"]) for d in docs]
    avgdl = sum(doc_lens) / n_docs if n_docs else 0.0
    if avgdl == 0.0:
        return [0.0] * n_docs

    df_counts: dict[str, int] = Counter()
    tf_per_doc: list[Counter[str]] = []
    for d in docs:
        tf = Counter(d["tokens"])
        tf_per_doc.append(tf)
        for tok in set(query_tokens):
            if tf[tok] > 0:
                df_counts[tok] += 1

    scores: list[float] = []
    for idx, tf in enumerate(tf_per_doc):
        dl = doc_lens[idx]
        s = 0.0
        for tok in query_tokens:
            freq = tf[tok]
            if freq == 0:
                continue
            df = df_counts[tok]
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * dl / avgdl)
            s += idf * (freq * (k1 + 1.0)) / denom
        scores.append(s)
    return scores


def _format_disagreements_block(scored_turns: pd.DataFrame, limit: int = 8) -> str:
    if (
        scored_turns.empty
        or "sent_score" not in scored_turns.columns
        or "vader_compound" not in scored_turns.columns
    ):
        return ""
    df = scored_turns.copy()
    df["abs_diff"] = (df["sent_score"].astype(float) - df["vader_compound"].astype(float)).abs()
    top = df.sort_values("abs_diff", ascending=False).head(limit)
    if top.empty:
        return ""

    lines = ["\n=== LARGEST VADER vs ROBERTA DISAGREEMENT TURNS ==="]
    for row in top.itertuples(index=False):
        ts_str = _fmt_ts(pd.to_datetime(row.timestamp))
        text_clean = str(row.text).replace("\n", " / ").strip()
        lines.append(
            f"- [{ts_str}] {row.sender}: \"{text_clean}\" | "
            f"RoBERTa={row.sent_label} ({float(row.sent_score):+.2f}), "
            f"VADER={row.vader_label} ({float(row.vader_compound):+.2f})"
        )
    return "\n".join(lines)


def retrieve_context(
    query: str,
    session_docs: list[dict],
    scored_turns: pd.DataFrame,
    metrics: dict,
    top_k: int = 6,
) -> tuple[str, list[dict]]:
    """Select the most relevant sessions via BM25 + temporal + sentiment/emotion boosts."""
    q_lower = query.lower()
    raw_words = set(TOKEN_RE.findall(q_lower))
    q_tokens = _tokenize(query)

    if not session_docs:
        return format_metrics_brief(metrics), []

    bm25 = _bm25_scores(q_tokens, session_docs)
    max_bm25 = max(bm25) if bm25 else 0.0
    norm_bm25 = [s / max_bm25 if max_bm25 > 0 else 0.0 for s in bm25]

    mentioned_months = {MONTH_MAP[w] for w in raw_words if w in MONTH_MAP}
    mentioned_years = set(YEAR_RE.findall(q_lower))
    wants_negative = bool(raw_words & NEGATIVE_INTENT_WORDS)
    wants_positive = bool(raw_words & POSITIVE_INTENT_WORDS)
    wants_disagreement = bool(raw_words & DISAGREEMENT_INTENT_WORDS)

    available_emotions = set(session_docs[0].get("emotion_means", {}).keys())
    mentioned_emotions = [e for e in available_emotions if e in q_lower]

    sent_arr = np.array([d["mean_sentiment"] for d in session_docs], dtype=float)
    s_min, s_max = float(sent_arr.min()), float(sent_arr.max())
    s_span = max(s_max - s_min, 1e-6)

    scored_indices: list[tuple[float, int]] = []
    for idx, doc in enumerate(session_docs):
        score = norm_bm25[idx] * 2.0

        # Temporal boost
        if doc["month_num"] in mentioned_months:
            score += 2.5
        if doc["year"] in mentioned_years:
            score += 1.0

        # Sentiment intent boost
        if wants_negative:
            score += 1.8 * ((s_max - doc["mean_sentiment"]) / s_span)
        if wants_positive:
            score += 1.8 * ((doc["mean_sentiment"] - s_min) / s_span)

        # Disagreement boost
        if wants_disagreement and doc["disagreement_count"] > 0:
            score += min(1.5, 0.35 * doc["disagreement_count"])

        # Emotion intent boost
        for emo in mentioned_emotions:
            score += 3.0 * float(doc["emotion_means"].get(emo, 0.0))

        # Tiny diversity/coverage tie-breaker favoring more substantive sessions
        score += min(0.2, 0.02 * doc["turn_count"])
        scored_indices.append((score, idx))

    scored_indices.sort(key=lambda pair: pair[0], reverse=True)
    k = max(1, min(top_k, len(session_docs)))
    selected = [session_docs[idx] for _, idx in scored_indices[:k]]

    parts = [format_metrics_brief(metrics), "\n=== RETRIEVED CONVERSATION SESSIONS ==="]
    for doc in selected:
        emo_txt = ", ".join(doc["top_emotions"]) if doc["top_emotions"] else "N/A"
        parts.append(
            f"\n--- Session {doc['session_id']} | {doc['date_start']} to {doc['date_end']} "
            f"| turns={doc['turn_count']} | mean_sent={doc['mean_sentiment']:+.2f} "
            f"| top_emotions={emo_txt} ---\n{doc['transcript']}"
        )

    if wants_disagreement:
        dis_block = _format_disagreements_block(scored_turns)
        if dis_block:
            parts.append(dis_block)

    return "\n".join(parts), selected


def build_chat_messages(
    system_context: str,
    history: list[dict],
    user_query: str,
    glossary: dict | None = None,
) -> list[dict]:
    """Assemble grounded chat messages for Ollama's /api/chat endpoint."""
    from analyzer.nuance import format_glossary_for_prompt

    glossary_block = format_glossary_for_prompt(glossary)
    glossary_section = f"\n\n{glossary_block}\n" if glossary_block else "\n"

    system_prompt = (
        "You are a careful, objective NLP analyst reviewing a timestamped chat log "
        "and automated classifier outputs (VADER baseline, Twitter-RoBERTa sentiment, "
        "GoEmotions, and optional LLM-refined scores when available). "
        "Use ONLY the context below as evidence.\n\n"
        "Guidelines:\n"
        "- Cite specific session IDs, dates, and brief quotes when answering.\n"
        "- Respect the slang & emoji nuance guide below; judge ambiguous emojis (like 😭 or 💀) "
        "and casual slang (like 'tf' or 'na') from surrounding conversation context.\n"
        "- Explicitly point out when the automated sentiment/emotion classifier appears "
        "to misread sarcasm, slang, inside jokes, or emojis.\n"
        "- Keep tone analytical and concise; do not invent facts or quotes.\n"
        "- If the retrieved excerpts do not contain enough evidence, say so clearly."
        f"{glossary_section}\n"
        f"{system_context}"
    )

    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    # Include the last few turns of conversation for natural follow-ups
    for msg in history[-6:]:
        role = msg.get("role")
        content = msg.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)})
    messages.append({"role": "user", "content": user_query})
    return messages


def stream_ollama_chat(
    model: str,
    messages: list[dict],
    base_url: str = "http://localhost:11434",
    timeout: float = 120.0,
    num_ctx: int = 16384,
) -> Iterator[str]:
    """Stream text chunks from a local Ollama /api/chat endpoint."""
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"num_ctx": num_ctx},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            chunk = json.loads(raw_line.decode("utf-8"))
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            content = chunk.get("message", {}).get("content", "")
            if content:
                yield content
            if chunk.get("done"):
                break
