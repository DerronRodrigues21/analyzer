"""Local experiment tracker: snapshots each run and builds a cross-run comparison graph."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analyzer.visualize import save_outputs

sns.set_theme(style="whitegrid", palette="muted", font_scale=0.95)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_RUNS_DIR = REPO_ROOT / "outputs" / "runs"


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip().lower()).strip("_")
    return cleaned[:40] or "run"


def load_run_history(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> list[dict]:
    """Read all recorded runs from history.jsonl."""
    hist_path = Path(runs_dir) / "history.jsonl"
    if not hist_path.exists():
        return []
    records: list[dict] = []
    for line in hist_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return records


def _write_run_history(records: list[dict], runs_dir: Path | str = DEFAULT_RUNS_DIR) -> Path:
    out_dir = Path(runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = out_dir / "history.jsonl"
    content = "\n".join(json.dumps(r) for r in records)
    hist_path.write_text((content + "\n") if content else "", encoding="utf-8")
    return hist_path


def make_run_comparison_fig(records: list[dict]) -> plt.Figure:
    """Plot a 2x2 experiment tracking figure comparing metrics across all saved runs."""
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    ax_sent, ax_mix, ax_corr, ax_judge = axes.flat

    if not records:
        for ax in axes.flat:
            ax.text(0.5, 0.5, "No runs saved yet", ha="center", va="center")
        fig.tight_layout()
        return fig

    x = np.arange(len(records))
    labels = [
        f"#{i + 1}\n{r.get('tag') or r.get('stage', 'run')}"
        for i, r in enumerate(records)
    ]

    # --- (1) Overall Mean Sentiment across runs ---
    overall_sent = [r.get("overall_mean_sentiment") for r in records]
    valid_x = [i for i, v in enumerate(overall_sent) if v is not None]
    valid_y = [float(overall_sent[i]) for i in valid_x]
    if valid_x:
        ax_sent.plot(
            valid_x,
            valid_y,
            marker="o",
            linewidth=2.4,
            markersize=7,
            color="#2563EB",
            label="Overall Mean",
        )
        for xi, yi in zip(valid_x, valid_y):
            ax_sent.annotate(
                f"{yi:+.3f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8.5,
            )
    ax_sent.axhline(0, color="#64748B", linestyle="--", linewidth=1, alpha=0.8)
    ax_sent.set_xticks(x)
    ax_sent.set_xticklabels(labels, fontsize=8.5)
    ax_sent.set_ylim(-1.05, 1.05)
    ax_sent.set_ylabel("Mean Sentiment Score")
    ax_sent.set_title("Overall Mean Sentiment Across Runs", fontweight="bold")
    ax_sent.legend(frameon=True, loc="best")

    # --- (2) Sentiment Label Distribution (% Pos / Neu / Neg) ---
    pos_vals = [float(r.get("positive_pct") or 0.0) for r in records]
    neu_vals = [float(r.get("neutral_pct") or 0.0) for r in records]
    neg_vals = [float(r.get("negative_pct") or 0.0) for r in records]

    width = min(0.55, 0.75)
    ax_mix.bar(x, pos_vals, width=width, color="#10B981", label="Positive %")
    ax_mix.bar(x, neu_vals, width=width, bottom=pos_vals, color="#94A3B8", label="Neutral %")
    bot_neg = [p + n for p, n in zip(pos_vals, neu_vals)]
    ax_mix.bar(x, neg_vals, width=width, bottom=bot_neg, color="#EF4444", label="Negative %")
    ax_mix.set_xticks(x)
    ax_mix.set_xticklabels(labels, fontsize=8.5)
    ax_mix.set_ylim(0, 112)
    ax_mix.set_ylabel("Share of Turns (%)")
    ax_mix.set_title("Sentiment Label Shift Across Runs", fontweight="bold")
    ax_mix.legend(frameon=True, loc="upper right", ncol=3, fontsize=8.5)

    # --- (3) Emotional Mirroring (r) & VADER/RoBERTa Agreement ---
    mir_vals = [r.get("mirroring_r") for r in records]
    mx = [i for i, v in enumerate(mir_vals) if v is not None]
    my = [float(mir_vals[i]) for i in mx]
    if mx:
        ax_corr.plot(
            mx,
            my,
            marker="s",
            linewidth=2.2,
            markersize=7,
            color="#7C3AED",
            label="Emotional Mirroring (r)",
        )
        for xi, yi in zip(mx, my):
            ax_corr.annotate(
                f"{yi:.2f}",
                (xi, yi),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8.5,
            )
    ax_corr.axhline(0, color="#64748B", linestyle="--", linewidth=1, alpha=0.8)
    ax_corr.set_xticks(x)
    ax_corr.set_xticklabels(labels, fontsize=8.5)
    ax_corr.set_ylim(-1.05, 1.05)
    ax_corr.set_ylabel("Correlation (r)")
    ax_corr.set_title("Emotional Mirroring (r) Across Runs", fontweight="bold")
    ax_corr.legend(frameon=True, loc="best")

    # --- (4) Human Audit Accuracy (%) OR LLM Judge Flips ---
    has_audit = any(r.get("audit_primary_acc_pct") is not None for r in records)
    if has_audit:
        for key, lbl, color, marker in [
            ("audit_primary_acc_pct", "Primary (Active)", "#2563EB", "o"),
            ("audit_roberta_acc_pct", "Raw RoBERTa", "#059669", "s"),
            ("audit_vader_acc_pct", "VADER Baseline", "#F59E0B", "^"),
        ]:
            pts_x = [i for i, r in enumerate(records) if r.get(key) is not None]
            pts_y = [float(records[i][key]) for i in pts_x]
            if pts_x:
                ax_judge.plot(
                    pts_x, pts_y, marker=marker, linewidth=2, markersize=7, color=color, label=lbl
                )
        ax_judge.set_ylim(0, 108)
        ax_judge.set_ylabel("Human-Verified Accuracy (%)")
        ax_judge.set_title("Human Spot-Check Accuracy Across Runs", fontweight="bold")
        ax_judge.legend(frameon=True, loc="best", fontsize=8.5)
    else:
        judged = [int(r.get("llm_judged") or 0) for r in records]
        flipped = [int(r.get("llm_flipped") or 0) for r in records]
        ax_judge.bar(x - 0.16, judged, width=0.32, color="#60A5FA", label="LLM Judged")
        ax_judge.bar(x + 0.16, flipped, width=0.32, color="#F43F5E", label="Labels Flipped")
        for xi, fl in zip(x, flipped):
            if fl > 0:
                ax_judge.text(xi + 0.16, fl + 0.5, str(fl), ha="center", va="bottom", fontsize=8.5)
        ax_judge.set_ylabel("Turns")
        ax_judge.set_title("LLM Nuance Judge Activity Across Runs", fontweight="bold")
        ax_judge.legend(frameon=True, loc="best", fontsize=8.5)

    ax_judge.set_xticks(x)
    ax_judge.set_xticklabels(labels, fontsize=8.5)

    fig.suptitle(
        f"Local Run History Comparison ({len(records)} run{'s' if len(records) != 1 else ''})",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return fig


def rebuild_comparison_graph(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> Path | None:
    """Regenerate outputs/runs/run_comparison.png from history.jsonl."""
    records = load_run_history(runs_dir)
    if not records:
        return None
    out_dir = Path(runs_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig = make_run_comparison_fig(records)
    graph_path = out_dir / "run_comparison.png"
    fig.savefig(graph_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return graph_path


def save_run_snapshot(
    messages_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    metrics: dict,
    *,
    stage: str,
    tag: str = "",
    normalize: bool = True,
    fast: bool = False,
    anonymize: bool = True,
    judge_stats: dict | None = None,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> tuple[dict, Path, Path | None]:
    """Save a complete run snapshot (charts + metrics + summary) and update run_comparison.png."""
    base = Path(runs_dir)
    base.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    ts_slug = now.strftime("%Y%m%d_%H%M%S")
    label_slug = _slugify(tag or stage)
    run_id = f"{ts_slug}_{label_slug}"
    run_folder = base / run_id
    # Avoid collision if two saves occur in the same second
    suffix = 1
    while run_folder.exists():
        run_id = f"{ts_slug}_{label_slug}_{suffix}"
        run_folder = base / run_id
        suffix += 1

    save_outputs(run_folder, messages_df, turns_df, metrics, save_turns_csv=False)

    if not turns_df.empty and "sentiment_score" in turns_df.columns:
        overall_sent = round(float(turns_df["sentiment_score"].astype(float).mean()), 4)
        lbl_dist = turns_df["sentiment_label"].value_counts(normalize=True) * 100.0
        pos_pct = round(float(lbl_dist.get("positive", 0.0)), 1)
        neu_pct = round(float(lbl_dist.get("neutral", 0.0)), 1)
        neg_pct = round(float(lbl_dist.get("negative", 0.0)), 1)
    else:
        overall_sent = None
        pos_pct = neu_pct = neg_pct = 0.0

    mc = metrics.get("model_comparison") or {}
    ov = metrics.get("overview") or {}
    mir = metrics.get("mirroring") or {}
    js = judge_stats or {}

    record = {
        "run_id": run_id,
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": tag.strip() or stage,
        "stage": stage,
        "fast_mode": bool(fast),
        "normalize_slang": bool(normalize),
        "anonymized": bool(anonymize),
        "total_messages": int(ov.get("total_messages", 0)),
        "total_turns": int(ov.get("total_turns", 0)),
        "total_sessions": int(ov.get("total_sessions", 0)),
        "overall_mean_sentiment": overall_sent,
        "positive_pct": pos_pct,
        "neutral_pct": neu_pct,
        "negative_pct": neg_pct,
        "mirroring_r": mir.get("r"),
        "vader_roberta_agree_pct": mc.get("label_agreement_pct"),
        "vader_roberta_r": mc.get("pearson_r"),
        "llm_model": js.get("model"),
        "llm_judged": int(js.get("judged_count", 0)),
        "llm_flipped": int(js.get("flipped_count", 0)),
        "llm_flip_rate_pct": js.get("flip_rate_pct"),
        "audit_graded": None,
        "audit_primary_acc_pct": None,
        "audit_roberta_acc_pct": None,
        "audit_vader_acc_pct": None,
        "folder": str(run_folder),
    }

    records = load_run_history(base)
    records.append(record)
    _write_run_history(records, base)
    graph_path = rebuild_comparison_graph(base)

    return record, run_folder, graph_path


def update_run_audit_accuracy(
    run_id: str,
    graded_count: int,
    primary_acc_pct: float,
    roberta_acc_pct: float | None = None,
    vader_acc_pct: float | None = None,
    runs_dir: Path | str = DEFAULT_RUNS_DIR,
) -> Path | None:
    """Attach human spot-check accuracy to an existing saved run and refresh the comparison graph."""
    records = load_run_history(runs_dir)
    updated = False
    for rec in records:
        if rec.get("run_id") == run_id:
            rec["audit_graded"] = int(graded_count)
            rec["audit_primary_acc_pct"] = round(float(primary_acc_pct), 1)
            if roberta_acc_pct is not None:
                rec["audit_roberta_acc_pct"] = round(float(roberta_acc_pct), 1)
            if vader_acc_pct is not None:
                rec["audit_vader_acc_pct"] = round(float(vader_acc_pct), 1)
            updated = True
            break
    if not updated:
        return None
    _write_run_history(records, runs_dir)
    return rebuild_comparison_graph(runs_dir)


def clear_run_history(runs_dir: Path | str = DEFAULT_RUNS_DIR) -> None:
    """Remove history.jsonl and run_comparison.png (keeps individual run folders intact)."""
    base = Path(runs_dir)
    (base / "history.jsonl").unlink(missing_ok=True)
    (base / "run_comparison.png").unlink(missing_ok=True)
