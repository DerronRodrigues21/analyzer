"""Level 1 shorthand normalization and Level 3 local LLM cascade judge for nuance."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_GLOSSARY_PATH = REPO_ROOT / "config" / "nuance_glossary.json"

_VALID_LABELS = {"positive", "neutral", "negative"}

_NEGATIVE_EMOTIONS = {
    "anger",
    "annoyance",
    "disapproval",
    "disgust",
    "sadness",
    "grief",
    "fear",
    "disappointment",
}
_POSITIVE_EMOTIONS = {
    "amusement",
    "joy",
    "love",
    "excitement",
    "gratitude",
    "admiration",
    "caring",
    "optimism",
    "approval",
}
_DEFAULT_EMOTION_CHOICES = [
    "amusement",
    "joy",
    "love",
    "excitement",
    "admiration",
    "approval",
    "caring",
    "curiosity",
    "gratitude",
    "optimism",
    "surprise",
    "confusion",
    "annoyance",
    "anger",
    "sadness",
    "disappointment",
    "disapproval",
    "fear",
    "embarrassment",
    "neutral",
]


def load_glossary(
    default_path: Path | str | None = DEFAULT_GLOSSARY_PATH,
    custom_path: Path | str | None = None,
    extra_normalizations: dict[str, str] | None = None,
    extra_nuance_notes: dict[str, str] | None = None,
) -> dict:
    """Load public default glossary and merge optional private JSON or UI overrides."""
    merged: dict = {
        "normalizations": {},
        "nuance_notes": {},
        "ambiguous_emojis": [],
        "ambiguous_slang": [],
    }

    def _merge_file(path_like: Path | str | None) -> None:
        if not path_like:
            return
        p = Path(path_like).expanduser()
        if not p.exists():
            return
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data.get("normalizations"), dict):
            merged["normalizations"].update(
                {str(k).strip().lower(): str(v).strip() for k, v in data["normalizations"].items() if str(k).strip()}
            )
        if isinstance(data.get("nuance_notes"), dict):
            merged["nuance_notes"].update(
                {str(k).strip(): str(v).strip() for k, v in data["nuance_notes"].items() if str(k).strip()}
            )
        for key in ("ambiguous_emojis", "ambiguous_slang"):
            if isinstance(data.get(key), list):
                existing = list(merged[key])
                for item in data[key]:
                    s = str(item).strip()
                    if s and s not in existing:
                        existing.append(s)
                merged[key] = existing

    _merge_file(default_path)
    _merge_file(custom_path)

    if extra_normalizations:
        for k, v in extra_normalizations.items():
            if k.strip() and v.strip():
                merged["normalizations"][k.strip().lower()] = v.strip()

    if extra_nuance_notes:
        for k, v in extra_nuance_notes.items():
            key_clean = k.strip()
            if key_clean and v.strip():
                merged["nuance_notes"][key_clean] = v.strip()
                # Automatically treat user-added single-token nuance terms as cascade triggers
                low = key_clean.lower()
                if " " not in low and low not in merged["ambiguous_slang"]:
                    merged["ambiguous_slang"].append(low)

    return merged


def normalize_text_for_scoring(text: str, normalizations: dict[str, str]) -> str:
    """Expand unambiguous shorthand tokens on a scoring copy without altering emojis/nuance."""
    if not text or not normalizations:
        return text

    # Whole-word case-insensitive match (only ASCII word boundaries)
    keys = sorted(normalizations.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z0-9_])",
        re.IGNORECASE,
    )

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1)
        replacement = normalizations[raw.lower()]
        # Preserve leading capitalization if original token was capitalized
        if raw[0].isupper() and not raw.isupper() and replacement:
            return replacement[0].upper() + replacement[1:]
        return replacement

    return pattern.sub(_replace, text)


def format_glossary_for_prompt(glossary: dict | None) -> str:
    """Format nuance notes for inclusion in Ollama prompts (Judge + Ask the Model)."""
    if not glossary:
        return ""
    notes: dict[str, str] = glossary.get("nuance_notes") or {}
    if not notes:
        return ""
    lines = ["=== CONVERSATIONAL SLANG & EMOJI NUANCE GUIDE ==="]
    for term, explanation in notes.items():
        lines.append(f"- `{term}`: {explanation}")
    return "\n".join(lines)


def _detect_triggers(
    row: object,
    ambiguous_emojis: list[str],
    slang_re: re.Pattern[str] | None,
    has_roberta: bool,
    min_disagreement: float,
) -> tuple[list[str], float]:
    """Return (trigger_reasons, priority_score) for routing a turn to the LLM judge."""
    text = str(getattr(row, "text", "") or "")
    reasons: list[str] = []
    priority = 0.0

    # 1. VADER vs RoBERTa disagreement
    if has_roberta:
        r_score = float(getattr(row, "sent_score", 0.0))
        v_score = float(getattr(row, "vader_compound", 0.0))
        r_lbl = str(getattr(row, "sent_label", ""))
        v_lbl = str(getattr(row, "vader_label", ""))
        diff = abs(r_score - v_score)
        if r_lbl != v_lbl and diff >= min_disagreement:
            reasons.append("model_disagreement")
            priority += 2.0 + diff
        elif r_lbl != v_lbl:
            priority += 0.5 * diff

    # 2. Context-dependent emojis (😭, 💀, etc.) — even when both classifiers agreed
    if any(em in text for em in ambiguous_emojis):
        reasons.append("ambiguous_emoji")
        priority += 2.5

    # 3. Context-dependent slang (tf, na, nah, lmao, custom nuance terms)
    if slang_re is not None and slang_re.search(text):
        reasons.append("nuance_slang")
        priority += 1.8

    # 4. Sentiment vs. GoEmotions polarity conflict (e.g., positive RoBERTa + anger/sadness GoEmotions)
    if has_roberta:
        r_score = float(getattr(row, "sent_score", 0.0))
        nn_emo = str(getattr(row, "top_non_neutral_emotion", "") or "").strip().lower()
        nn_score = float(getattr(row, "top_non_neutral_score", 0.0) or 0.0)
        if nn_emo in _NEGATIVE_EMOTIONS and nn_score >= 0.20 and r_score >= 0.25:
            reasons.append("sentiment_emotion_conflict")
            priority += 2.2 + nn_score
        elif nn_emo in _POSITIVE_EMOTIONS and nn_score >= 0.25 and r_score <= -0.30:
            reasons.append("sentiment_emotion_conflict")
            priority += 2.0 + nn_score

    return reasons, priority


def select_cascade_candidates(
    turns_df: pd.DataFrame,
    glossary: dict | None = None,
    max_turns: int = 150,
    min_disagreement: float = 0.5,
) -> pd.DataFrame:
    """Identify and rank turns that benefit from context-aware LLM re-scoring."""
    if turns_df.empty:
        return pd.DataFrame(columns=["turn_index", "cascade_reason", "cascade_priority"])

    gl = glossary or load_glossary()
    amb_emojis: list[str] = gl.get("ambiguous_emojis") or []
    amb_slang: list[str] = gl.get("ambiguous_slang") or []
    slang_re = (
        re.compile(
            r"(?<![A-Za-z0-9_])("
            + "|".join(re.escape(w) for w in sorted(amb_slang, key=len, reverse=True))
            + r")(?![A-Za-z0-9_])",
            re.IGNORECASE,
        )
        if amb_slang
        else None
    )
    has_roberta = "sent_score" in turns_df.columns and "sent_label" in turns_df.columns

    rows: list[dict] = []
    for idx, row in zip(turns_df.index, turns_df.itertuples(index=False)):
        reasons, priority = _detect_triggers(
            row, amb_emojis, slang_re, has_roberta, min_disagreement
        )
        if reasons:
            rows.append(
                {
                    "turn_index": idx,
                    "cascade_reason": ", ".join(reasons),
                    "cascade_priority": round(priority, 4),
                }
            )

    if not rows:
        return pd.DataFrame(columns=["turn_index", "cascade_reason", "cascade_priority"])

    cand_df = (
        pd.DataFrame(rows)
        .sort_values("cascade_priority", ascending=False)
        .head(max(1, int(max_turns)))
        .reset_index(drop=True)
    )
    return cand_df


def _build_turn_context(
    turns_df: pd.DataFrame,
    pos: int,
    context_window: int = 2,
) -> tuple[str, str]:
    """Return formatted (before_context, after_context) within the same session."""
    target = turns_df.iloc[pos]
    sess_id = target["session_id"]

    before_lines: list[str] = []
    for i in range(max(0, pos - context_window), pos):
        r = turns_df.iloc[i]
        if r["session_id"] == sess_id:
            txt = str(r["text"]).replace("\n", " / ").strip()
            before_lines.append(f"  {r['sender']}: {txt}")

    after_lines: list[str] = []
    for i in range(pos + 1, min(len(turns_df), pos + 2)):
        r = turns_df.iloc[i]
        if r["session_id"] == sess_id:
            txt = str(r["text"]).replace("\n", " / ").strip()
            after_lines.append(f"  {r['sender']}: {txt}")

    return (
        "\n".join(before_lines) if before_lines else "  (start of session)",
        "\n".join(after_lines) if after_lines else "  (end of session)",
    )


def _parse_judge_json(
    raw_text: str,
    valid_emotions: set[str] | None = None,
) -> tuple[str, float, str | None, str] | None:
    """Parse and validate {label, score, emotion, reason} returned by Ollama."""
    cleaned = raw_text.strip()
    # Strip markdown code fences if model wrapped JSON anyway
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", cleaned, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None

    label = str(obj.get("label", "")).strip().lower()
    if label not in _VALID_LABELS:
        return None
    try:
        score = float(obj.get("score", 0.0))
    except (TypeError, ValueError):
        score = 0.5 if label == "positive" else (-0.5 if label == "negative" else 0.0)
    score = max(-1.0, min(1.0, round(score, 4)))

    raw_emo = str(obj.get("emotion", "") or "").strip().lower()
    allowed = valid_emotions if valid_emotions is not None else set(_DEFAULT_EMOTION_CHOICES)
    emotion = raw_emo if raw_emo in allowed else None

    reason = str(obj.get("reason", "")).strip()[:240]
    return label, score, emotion, reason


def _query_ollama_judge(
    model: str,
    system_prompt: str,
    user_prompt: str,
    base_url: str = "http://localhost:11434",
    timeout: float = 60.0,
) -> str:
    url = f"{base_url.rstrip('/')}/api/chat"
    payload = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.1, "num_ctx": 4096},
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if data.get("error"):
        raise RuntimeError(str(data["error"]))
    return str(data.get("message", {}).get("content", ""))


def run_llm_cascade_judge(
    turns_df: pd.DataFrame,
    model: str,
    glossary: dict | None = None,
    base_url: str = "http://localhost:11434",
    max_turns: int = 150,
    min_disagreement: float = 0.5,
    context_window: int = 2,
    progress_cb: Callable[[int, int], None] | None = None,
    query_fn: Callable[[str, str, str, str], str] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Re-score ambiguous/nuanced turns with a local Ollama LLM using conversation context.

    Preserves raw `sent_score`/`sent_label` (RoBERTa) and `vader_compound`/`vader_label`,
    while updating primary `sentiment_score` and `sentiment_label` on judged turns.
    """
    out = turns_df.reset_index(drop=True).copy()
    out["llm_judged"] = False
    out["cascade_reason"] = ""
    out["llm_label"] = pd.Series([None] * len(out), dtype=object)
    out["llm_score"] = np.nan
    out["llm_emotion"] = pd.Series([None] * len(out), dtype=object)
    out["llm_reason"] = ""

    emo_cols = [c for c in out.columns if c.startswith("emo_")]
    available_emotions = [c[4:] for c in emo_cols] if emo_cols else list(_DEFAULT_EMOTION_CHOICES)
    valid_emo_set = set(available_emotions) | {"neutral"}

    gl = glossary or load_glossary()
    candidates = select_cascade_candidates(
        out, glossary=gl, max_turns=max_turns, min_disagreement=min_disagreement
    )
    if candidates.empty:
        return out, {
            "model": model,
            "candidate_count": 0,
            "judged_count": 0,
            "flipped_count": 0,
            "emotion_flipped_count": 0,
            "flip_rate_pct": 0.0,
            "failed_count": 0,
        }

    glossary_block = format_glossary_for_prompt(gl)
    emo_choices_str = ", ".join(sorted(e for e in valid_emo_set if e != "neutral") + ["neutral"])
    system_prompt = (
        "You are a nuanced conversational sentiment and emotion judge scoring ONE target message turn "
        "in an informal chat between friends/peers.\n"
        "Use the surrounding messages and the slang/emoji nuance guide below to understand "
        "humor, banter, teasing, sarcasm, shock, and casual phrasing—do NOT mistake playful roasting "
        "or exaggerated slang for genuine anger or sadness.\n\n"
        f"{glossary_block}\n\n"
        "Return ONLY valid JSON with exactly these four keys:\n"
        '{"label": "positive" | "neutral" | "negative", '
        '"score": <float from -1.0 to 1.0>, '
        f'"emotion": <one of: {emo_choices_str}>, '
        '"reason": "<concise 1-sentence justification>"}'
    )

    caller = query_fn or (
        lambda m, sp, up, url: _query_ollama_judge(m, sp, up, base_url=url)
    )

    total = len(candidates)
    judged = 0
    flipped = 0
    emo_flipped = 0
    failed = 0

    for step, cand in enumerate(candidates.itertuples(index=False), start=1):
        pos = int(cand.turn_index)
        row = out.iloc[pos]
        before_ctx, after_ctx = _build_turn_context(out, pos, context_window=context_window)
        target_text = str(row["text"]).replace("\n", " / ").strip()
        initial_label = str(row["sentiment_label"])
        initial_score = float(row["sentiment_score"])
        initial_emo = str(row.get("top_non_neutral_emotion") or "")
        initial_emo_score = float(row.get("top_non_neutral_score") or 0.0)
        emo_hint = (
            f" | GoEmotions guess: {initial_emo} ({initial_emo_score:.2f})"
            if initial_emo
            else ""
        )

        user_prompt = (
            f"Previous messages in this session:\n{before_ctx}\n\n"
            f"TARGET TURN to score:\n  {row['sender']}: {target_text}\n\n"
            f"Next message in this session:\n{after_ctx}\n\n"
            f"Initial classifier guess: {initial_label} ({initial_score:+.2f}){emo_hint} "
            f"[trigger: {cand.cascade_reason}]\n"
            "Score the TARGET TURN's true conversational sentiment and emotion in context."
        )

        try:
            raw_reply = caller(model, system_prompt, user_prompt, base_url)
            parsed = _parse_judge_json(raw_reply, valid_emotions=valid_emo_set)
        except Exception:  # noqa: BLE001
            parsed = None

        if parsed is None:
            failed += 1
        else:
            llm_lbl, llm_sc, llm_emo, llm_rsn = parsed
            out.at[pos, "llm_judged"] = True
            out.at[pos, "cascade_reason"] = cand.cascade_reason
            out.at[pos, "llm_label"] = llm_lbl
            out.at[pos, "llm_score"] = llm_sc
            out.at[pos, "llm_emotion"] = llm_emo
            out.at[pos, "llm_reason"] = llm_rsn
            out.at[pos, "sentiment_label"] = llm_lbl
            out.at[pos, "sentiment_score"] = llm_sc

            # Calibrate GoEmotions columns when LLM provided a valid emotion
            if llm_emo and emo_cols:
                old_emo = initial_emo.strip().lower()
                if llm_emo != old_emo:
                    emo_flipped += 1
                    # Dampen previous conflicting GoEmotions prediction
                    old_col = f"emo_{old_emo}"
                    if old_emo and old_col in out.columns and old_emo != "neutral":
                        out.at[pos, old_col] = round(float(out.at[pos, old_col]) * 0.15, 4)
                target_col = f"emo_{llm_emo}"
                if target_col in out.columns:
                    if llm_emo == "neutral":
                        out.at[pos, target_col] = max(float(out.at[pos, target_col]), 0.80)
                        if "top_emotion" in out.columns:
                            out.at[pos, "top_emotion"] = "neutral"
                        if "top_emotion_score" in out.columns:
                            out.at[pos, "top_emotion_score"] = out.at[pos, target_col]
                    else:
                        boosted = max(float(out.at[pos, target_col]), 0.75)
                        out.at[pos, target_col] = round(boosted, 4)
                        if "top_emotion" in out.columns:
                            out.at[pos, "top_emotion"] = llm_emo
                        if "top_emotion_score" in out.columns:
                            out.at[pos, "top_emotion_score"] = round(boosted, 4)
                        if "top_non_neutral_emotion" in out.columns:
                            out.at[pos, "top_non_neutral_emotion"] = llm_emo
                        if "top_non_neutral_score" in out.columns:
                            out.at[pos, "top_non_neutral_score"] = round(boosted, 4)

            judged += 1
            if llm_lbl != initial_label:
                flipped += 1

        if progress_cb is not None:
            progress_cb(step, total)

    stats = {
        "model": model,
        "candidate_count": int(total),
        "judged_count": int(judged),
        "flipped_count": int(flipped),
        "emotion_flipped_count": int(emo_flipped),
        "flip_rate_pct": round(100.0 * flipped / judged, 1) if judged else 0.0,
        "failed_count": int(failed),
    }
    return out, stats
