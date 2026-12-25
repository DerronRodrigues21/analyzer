"""Local sentiment and emotion inference (VADER baseline + Hugging Face transformers)."""

from __future__ import annotations

import threading
from typing import Callable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DEFAULT_SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
DEFAULT_EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"


class AnalysisCancelledError(Exception):
    """Raised when an in-progress scoring job is cancelled by the user."""


def select_device() -> str:
    """Choose the best available local compute device (MPS -> CUDA -> CPU)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _vader_label(compound: float) -> str:
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def score_vader(texts: list[str]) -> pd.DataFrame:
    """Run rule-based VADER sentiment scoring as a fast baseline."""
    analyzer = SentimentIntensityAnalyzer()
    compounds = [float(analyzer.polarity_scores(t)["compound"]) for t in texts]
    labels = [_vader_label(c) for c in compounds]
    return pd.DataFrame({"vader_compound": compounds, "vader_label": labels})


def _normalize_sentiment_labels(id2label: dict[int, str]) -> dict[str, int]:
    """Map model output label names to negative/neutral/positive indices."""
    norm: dict[str, int] = {}
    for idx, raw_label in id2label.items():
        key = str(raw_label).strip().lower()
        if key in ("negative", "neg", "label_0"):
            norm["negative"] = int(idx)
        elif key in ("neutral", "neu", "label_1"):
            norm["neutral"] = int(idx)
        elif key in ("positive", "pos", "label_2"):
            norm["positive"] = int(idx)
    if set(norm.keys()) != {"negative", "neutral", "positive"}:
        # Standard 3-class fallback order
        norm = {"negative": 0, "neutral": 1, "positive": 2}
    return norm


def _run_batched_inference(
    model_name: str,
    texts: list[str],
    batch_size: int,
    device: str,
    activation: str,
    desc: str,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, dict[int, str]]:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelledError("Cancelled before loading model.")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    def _infer(target_device: str) -> np.ndarray:
        model.to(target_device)
        model.eval()
        chunks: list[np.ndarray] = []
        starts = list(range(0, len(texts), batch_size))
        total_batches = max(1, len(starts))
        with torch.no_grad():
            for batch_idx, start in enumerate(
                tqdm(
                    starts,
                    desc=desc,
                    unit="batch",
                    disable=len(texts) < batch_size * 2,
                ),
                start=1,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    raise AnalysisCancelledError(f"Cancelled during {desc}.")
                batch = texts[start : start + batch_size]
                encoded = tokenizer(
                    batch,
                    truncation=True,
                    max_length=256,
                    padding=True,
                    return_tensors="pt",
                )
                encoded = {k: v.to(target_device) for k, v in encoded.items()}
                logits = model(**encoded).logits
                if activation == "softmax":
                    probs = torch.softmax(logits, dim=-1)
                else:
                    probs = torch.sigmoid(logits)
                chunks.append(probs.detach().cpu().numpy())
                if progress_cb is not None:
                    progress_cb(batch_idx, total_batches)
        return np.vstack(chunks) if chunks else np.empty((0, model.config.num_labels))

    try:
        scores = _infer(device)
    except AnalysisCancelledError:
        raise
    except RuntimeError:
        if device != "cpu":
            scores = _infer("cpu")
        else:
            raise

    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    return scores, id2label


def score_transformer_sentiment(
    texts: list[str],
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    batch_size: int = 32,
    device: str | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Run local 3-class transformer sentiment classification."""
    if not texts:
        return pd.DataFrame(
            columns=["sent_neg", "sent_neu", "sent_pos", "sent_score", "sent_label"]
        )

    target_device = device or select_device()
    probs, id2label = _run_batched_inference(
        model_name=model_name,
        texts=texts,
        batch_size=batch_size,
        device=target_device,
        activation="softmax",
        desc="RoBERTa sentiment",
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )
    idx_map = _normalize_sentiment_labels(id2label)
    neg = probs[:, idx_map["negative"]]
    neu = probs[:, idx_map["neutral"]]
    pos = probs[:, idx_map["positive"]]

    label_names = ["negative", "neutral", "positive"]
    stacked = np.vstack([neg, neu, pos]).T
    top_labels = [label_names[i] for i in np.argmax(stacked, axis=1)]

    return pd.DataFrame(
        {
            "sent_neg": neg.astype(float),
            "sent_neu": neu.astype(float),
            "sent_pos": pos.astype(float),
            "sent_score": (pos - neg).astype(float),
            "sent_label": top_labels,
        }
    )


def score_emotions(
    texts: list[str],
    model_name: str = DEFAULT_EMOTION_MODEL,
    batch_size: int = 32,
    device: str | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Run local multi-label emotion classification (GoEmotions 28 classes)."""
    if not texts:
        return (
            pd.DataFrame(
                columns=[
                    "top_emotion",
                    "top_emotion_score",
                    "top_non_neutral_emotion",
                    "top_non_neutral_score",
                ]
            ),
            [],
        )

    target_device = device or select_device()
    probs, id2label = _run_batched_inference(
        model_name=model_name,
        texts=texts,
        batch_size=batch_size,
        device=target_device,
        activation="sigmoid",
        desc="GoEmotions",
        cancel_event=cancel_event,
        progress_cb=progress_cb,
    )

    ordered_indices = sorted(id2label.keys())
    labels = [id2label[i].strip().lower() for i in ordered_indices]
    mat = probs[:, ordered_indices]

    top_idx = np.argmax(mat, axis=1)
    top_emotion = [labels[i] for i in top_idx]
    top_score = mat[np.arange(len(texts)), top_idx].astype(float)

    non_neutral_mask = np.array([lbl != "neutral" for lbl in labels], dtype=bool)
    nn_labels = [lbl for lbl, keep in zip(labels, non_neutral_mask) if keep]
    nn_mat = mat[:, non_neutral_mask] if nn_labels else mat
    nn_label_list = nn_labels if nn_labels else labels

    nn_idx = np.argmax(nn_mat, axis=1)
    top_nn_emotion = [nn_label_list[i] for i in nn_idx]
    top_nn_score = nn_mat[np.arange(len(texts)), nn_idx].astype(float)

    data: dict[str, object] = {
        "top_emotion": top_emotion,
        "top_emotion_score": top_score,
        "top_non_neutral_emotion": top_nn_emotion,
        "top_non_neutral_score": top_nn_score,
    }
    for j, lbl in enumerate(labels):
        data[f"emo_{lbl}"] = mat[:, j].astype(float)

    return pd.DataFrame(data), labels


def score_turns(
    turns_df: pd.DataFrame,
    fast: bool = False,
    batch_size: int = 32,
    device: str | None = None,
    glossary: dict | None = None,
    normalize: bool = True,
    cancel_event: threading.Event | None = None,
    progress_cb: Callable[[float, str], None] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Score merged conversation turns with VADER and optionally local transformers."""
    scored = turns_df.reset_index(drop=True).copy()
    if scored.empty:
        for col in [
            "vader_compound",
            "vader_label",
            "sentiment_score",
            "sentiment_label",
            "top_emotion",
        ]:
            scored[col] = pd.Series(dtype=object)
        return scored, []

    if cancel_event is not None and cancel_event.is_set():
        raise AnalysisCancelledError("Cancelled before scoring.")

    raw_texts = scored["text"].fillna("").astype(str).tolist()
    if normalize:
        from analyzer.nuance import load_glossary, normalize_text_for_scoring

        gl = glossary if glossary is not None else load_glossary()
        norm_map = gl.get("normalizations") or {}
        scoring_texts = [normalize_text_for_scoring(t, norm_map) for t in raw_texts]
    else:
        scoring_texts = raw_texts
    scored["scoring_text"] = scoring_texts

    if progress_cb is not None:
        progress_cb(0.15, "Scoring VADER baseline...")
    vader_df = score_vader(scoring_texts)
    scored = pd.concat([scored, vader_df], axis=1)

    if fast:
        scored["sentiment_score"] = scored["vader_compound"].astype(float)
        scored["sentiment_label"] = scored["vader_label"]
        scored["top_emotion"] = None
        if progress_cb is not None:
            progress_cb(0.9, "Finalizing metrics...")
        return scored, []

    target_device = device or select_device()
    if progress_cb is not None:
        progress_cb(0.20, f"Loading Twitter-RoBERTa on {target_device}...")
    sent_df = score_transformer_sentiment(
        scoring_texts,
        batch_size=batch_size,
        device=target_device,
        cancel_event=cancel_event,
        progress_cb=(
            lambda done, tot: progress_cb(
                0.20 + 0.35 * (done / tot),
                f"RoBERTa sentiment ({done}/{tot} batches on {target_device})...",
            )
            if progress_cb is not None
            else None
        ),
    )
    if progress_cb is not None:
        progress_cb(0.55, f"Loading GoEmotions on {target_device}...")
    emo_df, emotion_labels = score_emotions(
        scoring_texts,
        batch_size=batch_size,
        device=target_device,
        cancel_event=cancel_event,
        progress_cb=(
            lambda done, tot: progress_cb(
                0.55 + 0.35 * (done / tot),
                f"GoEmotions ({done}/{tot} batches on {target_device})...",
            )
            if progress_cb is not None
            else None
        ),
    )
    scored = pd.concat([scored, sent_df, emo_df], axis=1)
    scored["sentiment_score"] = scored["sent_score"].astype(float)
    scored["sentiment_label"] = scored["sent_label"]
    return scored, emotion_labels
