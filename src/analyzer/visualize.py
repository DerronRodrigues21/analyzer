"""Visualization charts and report writers (PNG, Markdown, JSON, CSV)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted", font_scale=0.95)

PALETTE = ["#2563EB", "#E11D48", "#059669", "#D97706", "#7C3AED", "#0891B2"]


def _speaker_colors(speakers: list[str]) -> dict[str, str]:
    return {sp: PALETTE[i % len(PALETTE)] for i, sp in enumerate(speakers)}


def make_sentiment_timeline_fig(metrics: dict) -> plt.Figure:
    records = metrics["timeline"]["records"]
    speakers = metrics["overview"]["speakers"]
    colors = _speaker_colors(speakers)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(11, 6.8), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )

    if records:
        dates = pd.to_datetime([r["period"] for r in records])
        volumes = [r["volume"] for r in records]

        for sp in speakers:
            vals = [r["by_speaker"].get(sp) for r in records]
            series = pd.Series(vals, index=dates, dtype=float)
            if series.notna().any():
                ax_top.plot(
                    series.index,
                    series.values,
                    marker="o",
                    markersize=4,
                    linewidth=2,
                    color=colors[sp],
                    label=sp,
                )

        ax_top.axhline(0, color="#64748B", linestyle="--", linewidth=1, alpha=0.8)
        ax_top.set_ylim(-1.05, 1.05)
        ax_top.set_ylabel("Mean Sentiment Score")
        freq_label = "Weekly" if metrics["timeline"]["freq"] == "W" else "Monthly"
        ax_top.set_title(f"{freq_label} Sentiment Trajectory by Speaker", fontweight="bold")
        ax_top.legend(frameon=True, loc="best")

        freq = metrics["timeline"]["freq"]
        bar_width = 5 if freq == "W" else 20
        ax_bot.bar(dates, volumes, width=bar_width, color="#94A3B8", edgecolor="white")
        ax_bot.set_ylabel("Messages")
        ax_bot.set_title(f"{freq_label} Message Volume", fontweight="bold")

        multi_year = dates.year.nunique() > 1
        if freq == "W":
            step = 1 if len(dates) <= 18 else max(2, len(dates) // 14)
            tick_dates = dates[::step]
            fmt = "%b %d '%y" if multi_year else "%b %d"
            ax_bot.set_xlabel("Week Starting")
        else:
            step = 1 if len(dates) <= 15 else max(2, len(dates) // 12)
            tick_dates = dates[::step]
            fmt = "%b %Y"
            ax_bot.set_xlabel("Month")

        ax_bot.set_xticks(tick_dates)
        ax_bot.xaxis.set_major_formatter(mdates.DateFormatter(fmt))
        plt.setp(ax_bot.get_xticklabels(), rotation=40, ha="right")
    else:
        ax_top.text(0.5, 0.5, "No timeline data", ha="center", va="center")

    fig.tight_layout()
    return fig


def make_emotion_breakdown_fig(metrics: dict) -> plt.Figure:
    speakers = metrics["overview"]["speakers"]
    colors = _speaker_colors(speakers)
    overall_emos = metrics.get("overall_emotions") or {}

    if overall_emos:
        top_emos = list(overall_emos.keys())[:10]
        top_emos_rev = top_emos[::-1]
        y = np.arange(len(top_emos_rev))
        n_sp = max(1, len(speakers))
        bar_h = min(0.38, 0.78 / n_sp)

        fig, ax = plt.subplots(figsize=(10, 6))
        for i, sp in enumerate(speakers):
            sp_emos = (
                metrics["speakers"][sp].get("all_emotions")
                or metrics["speakers"][sp].get("top_emotions", {})
            )
            vals = [sp_emos.get(e, 0.0) for e in top_emos_rev]
            offset = (i - (n_sp - 1) / 2.0) * bar_h
            ax.barh(
                y + offset,
                vals,
                height=bar_h,
                color=colors[sp],
                label=sp,
                alpha=0.9,
            )

        ax.set_yticks(y)
        ax.set_yticklabels([e.capitalize() for e in top_emos_rev])
        ax.set_xlabel("Mean Multi-Label Probability")
        ax.set_title("Top Non-Neutral Emotions by Speaker (GoEmotions)", fontweight="bold")
        ax.legend(frameon=True, loc="lower right")
        fig.tight_layout()
        return fig

    # Fallback for --fast mode (VADER only): Sentiment distribution %
    fig, ax = plt.subplots(figsize=(9, 4.8))
    labels = ["positive", "neutral", "negative"]
    x = np.arange(len(speakers))
    pos_vals = [metrics["speakers"][sp]["positive_pct"] for sp in speakers]
    neu_vals = [metrics["speakers"][sp]["neutral_pct"] for sp in speakers]
    neg_vals = [metrics["speakers"][sp]["negative_pct"] for sp in speakers]

    ax.bar(x, pos_vals, color="#10B981", label="Positive")
    ax.bar(x, neu_vals, bottom=pos_vals, color="#94A3B8", label="Neutral")
    bottom_neg = [p + n for p, n in zip(pos_vals, neu_vals)]
    ax.bar(x, neg_vals, bottom=bottom_neg, color="#EF4444", label="Negative")

    ax.set_xticks(x)
    ax.set_xticklabels(speakers)
    ax.set_ylabel("Share of Turns (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Sentiment Label Distribution by Speaker (VADER Baseline)", fontweight="bold")
    ax.legend(frameon=True, loc="upper right")
    fig.tight_layout()
    return fig


def make_activity_heatmap_fig(metrics: dict) -> plt.Figure:
    counts_hm: pd.DataFrame = metrics["heatmap"]["counts"]
    sent_hm: pd.DataFrame = metrics["heatmap"]["sentiment"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 4.8))

    if not counts_hm.empty:
        sns.heatmap(
            counts_hm,
            cmap="YlGnBu",
            ax=ax1,
            cbar_kws={"label": "Messages"},
            linewidths=0.3,
            linecolor="white",
        )
    ax1.set_title("Message Activity (Day × Hour)", fontweight="bold")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("")

    if not sent_hm.empty and sent_hm.notna().any().any():
        sns.heatmap(
            sent_hm.astype(float),
            cmap="RdBu",
            center=0.0,
            vmin=-0.8,
            vmax=0.8,
            ax=ax2,
            cbar_kws={"label": "Mean Sentiment"},
            linewidths=0.3,
            linecolor="white",
        )
    else:
        ax2.text(0.5, 0.5, "No sentiment data", ha="center", va="center")
    ax2.set_title("Mean Sentiment (Day × Hour)", fontweight="bold")
    ax2.set_xlabel("Hour of Day")
    ax2.set_ylabel("")

    fig.tight_layout()
    return fig


def make_dynamics_fig(messages_df: pd.DataFrame, metrics: dict) -> plt.Figure:
    speakers = metrics["overview"]["speakers"]
    colors = _speaker_colors(speakers)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0))
    ax_init, ax_lat, ax_mix, ax_mir = axes.flat

    # (a) Session Initiation Share
    init_pcts = [metrics["initiations"].get(sp, {}).get("pct", 0.0) for sp in speakers]
    init_cnts = [metrics["initiations"].get(sp, {}).get("count", 0) for sp in speakers]
    bars = ax_init.bar(
        speakers,
        init_pcts,
        color=[colors[sp] for sp in speakers],
        width=0.55,
    )
    for bar, pct, cnt in zip(bars, init_pcts, init_cnts):
        ax_init.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.5,
            f"{pct:.1f}% ({cnt})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax_init.set_ylim(0, max(init_pcts + [10]) * 1.22)
    ax_init.set_ylabel("Share of Sessions (%)")
    ax_init.set_title("Session Initiation Share", fontweight="bold")

    # (b) Reply Latency Distribution (capped at 95th percentile)
    replies = messages_df[
        messages_df["is_reply"] & messages_df["reply_latency_min"].notna()
    ]
    if not replies.empty:
        cap = float(replies["reply_latency_min"].quantile(0.95))
        cap = max(cap, 1.0)
        trimmed = replies[replies["reply_latency_min"] <= cap]
        data_per_sp = [
            trimmed.loc[trimmed["sender"] == sp, "reply_latency_min"].to_numpy(dtype=float)
            for sp in speakers
        ]
        if any(len(arr) > 0 for arr in data_per_sp):
            bp = ax_lat.boxplot(
                data_per_sp,
                tick_labels=speakers,
                patch_artist=True,
                medianprops={"color": "#0F172A", "linewidth": 2},
            )
            for patch, sp in zip(bp["boxes"], speakers):
                patch.set_facecolor(colors[sp])
                patch.set_alpha(0.65)
            ax_lat.set_ylabel("Minutes (capped at 95th pct)")
            ax_lat.set_title("Reply Latency Distribution", fontweight="bold")
        else:
            ax_lat.text(0.5, 0.5, "No reply latency data", ha="center", va="center")
    else:
        ax_lat.text(0.5, 0.5, "No reply latency data", ha="center", va="center")

    # (c) Content Mix (Text / Media / Shared Links / Reactions Received)
    categories = ["Text", "Media", "Links", "Reactions Rx"]
    x = np.arange(len(categories))
    width = min(0.35, 0.72 / max(1, len(speakers)))
    for i, sp in enumerate(speakers):
        st = metrics["speakers"][sp]
        vals = [
            st["text_count"],
            st["media_sent"],
            st["shared_links"],
            st["reactions_received"],
        ]
        offset = (i - (len(speakers) - 1) / 2.0) * width
        ax_mix.bar(x + offset, vals, width=width, color=colors[sp], label=sp, alpha=0.9)
    ax_mix.set_xticks(x)
    ax_mix.set_xticklabels(categories)
    ax_mix.set_ylabel("Count")
    ax_mix.set_title("Content & Engagement Mix", fontweight="bold")
    ax_mix.legend(frameon=True, loc="best")

    # (d) Emotional Mirroring Scatter
    mir = metrics["mirroring"]
    pairs = mir.get("pairs") or []
    if len(pairs) >= 2 and len(mir.get("speakers", [])) == 2:
        arr = np.array(pairs, dtype=float)
        xs, ys = arr[:, 0], arr[:, 1]
        sp_a, sp_b = mir["speakers"]
        ax_mir.scatter(xs, ys, alpha=0.7, color="#4F46E5", edgecolor="white", s=45)
        if np.std(xs) > 0:
            slope, intercept = np.polyfit(xs, ys, 1)
            x_line = np.linspace(xs.min(), xs.max(), 50)
            ax_mir.plot(x_line, slope * x_line + intercept, color="#E11D48", linewidth=2)
        r_txt = f"r = {mir['r']:.2f}" if mir["r"] is not None else "r = N/A"
        if mir["p_value"] is not None:
            p_txt = ", p < 0.001" if mir["p_value"] < 0.001 else f", p = {mir['p_value']:.3f}"
        else:
            p_txt = ""
        ax_mir.set_xlabel(f"{sp_a} Mean Session Sentiment")
        ax_mir.set_ylabel(f"{sp_b} Mean Session Sentiment")
        ax_mir.set_title(
            f"Emotional Mirroring ({r_txt}{p_txt}, n={mir['n_sessions']})",
            fontweight="bold",
        )
    else:
        ax_mir.text(0.5, 0.5, "Insufficient paired sessions", ha="center", va="center")
        ax_mir.set_title("Emotional Mirroring", fontweight="bold")

    fig.tight_layout()
    return fig


def make_model_comparison_fig(turns_df: pd.DataFrame, metrics: dict) -> plt.Figure | None:
    mc = metrics.get("model_comparison")
    if not mc or turns_df.empty or "sent_score" not in turns_df.columns:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))

    v_vals = turns_df["vader_compound"].to_numpy(dtype=float)
    r_vals = turns_df["sent_score"].to_numpy(dtype=float)
    has_emoji = turns_df["emoji_count"].to_numpy(dtype=int) > 0

    ax1.scatter(
        v_vals[~has_emoji],
        r_vals[~has_emoji],
        alpha=0.55,
        s=28,
        color="#2563EB",
        label="Text only",
    )
    if has_emoji.any():
        ax1.scatter(
            v_vals[has_emoji],
            r_vals[has_emoji],
            alpha=0.75,
            s=36,
            color="#F59E0B",
            marker="^",
            label="Contains emoji",
        )
    ax1.axhline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.axvline(0, color="#94A3B8", linestyle="--", linewidth=0.9)
    ax1.plot([-1, 1], [-1, 1], color="#64748B", linestyle=":", linewidth=1, alpha=0.7)
    r_str = f"r = {mc['pearson_r']:.2f}" if mc["pearson_r"] is not None else "r = N/A"
    ax1.set_xlabel("VADER Compound Score")
    ax1.set_ylabel("RoBERTa Polarity (P_pos − P_neg)")
    ax1.set_title(
        f"VADER vs. RoBERTa Polarity ({r_str}, Agree {mc['label_agreement_pct']:.1f}%)",
        fontweight="bold",
    )
    ax1.set_xlim(-1.05, 1.05)
    ax1.set_ylim(-1.05, 1.05)
    ax1.legend(frameon=True, loc="upper left")

    labels = ["negative", "neutral", "positive"]
    cm_dict = mc["confusion_matrix"]
    cm_arr = np.array(
        [[cm_dict[r][c] for c in labels] for r in labels], dtype=int
    )
    sns.heatmap(
        cm_arr,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[l.capitalize() for l in labels],
        yticklabels=[l.capitalize() for l in labels],
        ax=ax2,
        cbar=False,
    )
    ax2.set_xlabel("RoBERTa Label")
    ax2.set_ylabel("VADER Label")
    ax2.set_title("Label Agreement Confusion Matrix", fontweight="bold")

    fig.tight_layout()
    return fig


def _serializable_metrics(metrics: dict) -> dict:
    clean_speakers = {
        sp: {k: v for k, v in vals.items() if k != "all_emotions"}
        for sp, vals in metrics["speakers"].items()
    }
    return {
        "overview": metrics["overview"],
        "speakers": clean_speakers,
        "initiations": metrics["initiations"],
        "latency": metrics["latency"],
        "mirroring": {
            "speakers": metrics["mirroring"]["speakers"],
            "r": metrics["mirroring"]["r"],
            "p_value": metrics["mirroring"]["p_value"],
            "n_sessions": metrics["mirroring"]["n_sessions"],
        },
        "timeline": metrics["timeline"],
        "model_comparison": metrics["model_comparison"],
        "overall_emotions": metrics["overall_emotions"],
    }


def _build_summary_markdown(metrics: dict, chart_files: list[str]) -> str:
    ov = metrics["overview"]
    lines = [
        "# Conversation Analysis Summary",
        "",
        "## Overview",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Date range | `{ov['date_start']}` → `{ov['date_end']}` ({ov['span_days']} days) |",
        f"| Active days | {ov['active_days']} |",
        f"| Total messages | {ov['total_messages']:,} ({ov['messages_per_active_day']} / active day) |",
        f"| Text messages | {ov['text_messages']:,} |",
        f"| Merged turns | {ov['total_turns']:,} |",
        f"| Sessions | {ov['total_sessions']:,} |",
        "",
        "## Speaker Metrics",
        "",
        "| Speaker | Messages | Share | Turns | Avg Words | Avg Burst | Emoji/100 | Reactions Rx | Mean Sentiment | Initiations | Median Reply (min) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sp in ov["speakers"]:
        st = metrics["speakers"][sp]
        init = metrics["initiations"].get(sp, {})
        lat = metrics["latency"]["by_speaker"].get(sp, {})
        med_lat = f"{lat['median_min']:.1f}" if lat.get("median_min") is not None else "N/A"
        ms = f"{st['mean_sentiment']:.3f}" if st["mean_sentiment"] is not None else "N/A"
        lines.append(
            f"| {sp} | {st['message_count']:,} | {st['message_share_pct']:.1f}% | "
            f"{st['turn_count']:,} | {st['avg_words_per_msg']:.1f} | "
            f"{st['avg_burst_length']:.2f} | {st['emoji_rate_per_100_msgs']:.1f} | "
            f"{st['reactions_received']:,} | {ms} | "
            f"{init.get('pct', 0.0):.1f}% ({init.get('count', 0)}) | {med_lat} |"
        )

    mir = metrics["mirroring"]
    if len(mir.get("speakers", [])) == 2 and mir["n_sessions"] >= 2:
        r_str = f"{mir['r']:.3f}" if mir["r"] is not None else "N/A"
        p_str = f"{mir['p_value']:.4f}" if mir["p_value"] is not None else "N/A"
        lines.extend(
            [
                "",
                "## Emotional Mirroring",
                "",
                f"Session-level sentiment correlation between **{mir['speakers'][0]}** and "
                f"**{mir['speakers'][1]}**: `r = {r_str}` (`p = {p_str}`, `n = {mir['n_sessions']}` paired sessions).",
            ]
        )

    mc = metrics.get("model_comparison")
    if mc:
        r_str = f"{mc['pearson_r']:.3f}" if mc["pearson_r"] is not None else "N/A"
        lines.extend(
            [
                "",
                "## Model Comparison (VADER vs. Twitter-RoBERTa)",
                "",
                f"- **Turns evaluated:** {mc['n_turns']:,}",
                f"- **Label agreement:** {mc['label_agreement_pct']:.1f}%",
                f"- **Polarity correlation:** `r = {r_str}`",
                f"- **Disagreements:** {mc['disagreement_count']:,} "
                f"({mc['emoji_disagreement_count']:,} containing emojis)",
            ]
        )

    overall_emos = metrics.get("overall_emotions") or {}
    if overall_emos:
        lines.extend(
            [
                "",
                "## Top Non-Neutral Emotions (GoEmotions)",
                "",
                "| Emotion | Mean Probability |",
                "| --- | ---: |",
            ]
        )
        for emo, score in overall_emos.items():
            lines.append(f"| {emo.capitalize()} | {score:.4f} |")

    lines.extend(["", "## Charts", ""])
    for fname in chart_files:
        title = Path(fname).stem.replace("_", " ").title()
        lines.append(f"### {title}\n\n![{title}]({fname})\n")

    return "\n".join(lines).rstrip() + "\n"


def save_outputs(
    output_dir: Path | str,
    messages_df: pd.DataFrame,
    turns_df: pd.DataFrame,
    metrics: dict,
    save_turns_csv: bool = True,
) -> list[Path]:
    """Render all charts and save metrics.json, summary.md, and optional turns_scored.csv."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved: list[Path] = []
    chart_names: list[str] = []

    def _save_fig(fig: plt.Figure | None, name: str) -> None:
        if fig is None:
            return
        path = out / name
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        saved.append(path)
        chart_names.append(name)

    _save_fig(make_sentiment_timeline_fig(metrics), "01_sentiment_timeline.png")
    _save_fig(make_emotion_breakdown_fig(metrics), "02_emotion_breakdown.png")
    _save_fig(make_activity_heatmap_fig(metrics), "03_activity_heatmap.png")
    _save_fig(make_dynamics_fig(messages_df, metrics), "04_conversational_dynamics.png")
    _save_fig(
        make_model_comparison_fig(turns_df, metrics), "05_model_comparison.png"
    )

    metrics_path = out / "metrics.json"
    metrics_path.write_text(
        json.dumps(_serializable_metrics(metrics), indent=2), encoding="utf-8"
    )
    saved.append(metrics_path)

    summary_path = out / "summary.md"
    summary_path.write_text(
        _build_summary_markdown(metrics, chart_names), encoding="utf-8"
    )
    saved.append(summary_path)

    if save_turns_csv:
        csv_path = out / "turns_scored.csv"
        turns_df.to_csv(csv_path, index=False)
        saved.append(csv_path)

    return saved
