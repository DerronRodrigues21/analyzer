"""Command-line interface for the analyzer pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from analyzer.dynamics import compute_dynamics
from analyzer.nuance import load_glossary, run_llm_cascade_judge
from analyzer.parser import convert_html_to_txt, load_chat
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.sentiment import score_turns, select_device
from analyzer.tracker import save_run_snapshot
from analyzer.visualize import save_outputs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analyzer",
        description="Local-first sentiment, emotion, and dynamics pipeline for chat logs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the full analysis pipeline on a chat file or folder.")
    run_p.add_argument(
        "--input", required=True, help="Path to .txt, .html, .csv, or HTML chat folder."
    )
    run_p.add_argument(
        "--output", required=True, help="Directory where charts and reports will be written."
    )
    run_p.add_argument(
        "--anonymize",
        action="store_true",
        help="Replace speaker names with Speaker A, Speaker B, ... before analysis.",
    )
    run_p.add_argument(
        "--fast",
        action="store_true",
        help="Use VADER baseline only (skips Hugging Face transformer models).",
    )
    run_p.add_argument(
        "--session-gap",
        type=int,
        default=180,
        help="Silence gap in minutes that starts a new session (default: 180).",
    )
    run_p.add_argument(
        "--turn-gap",
        type=int,
        default=2,
        help="Max gap in minutes for merging consecutive messages into one turn (default: 2).",
    )
    run_p.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size for transformer inference (default: 32).",
    )
    run_p.add_argument(
        "--glossary",
        default=None,
        help="Optional path to a private custom slang/nuance JSON glossary merged with defaults.",
    )
    run_p.add_argument(
        "--no-normalize",
        action="store_true",
        help="Disable Level 1 unambiguous shorthand normalization before scoring.",
    )
    run_p.add_argument(
        "--llm-judge",
        action="store_true",
        help="Enable Level 3 context-aware Ollama LLM cascade judge on ambiguous turns.",
    )
    run_p.add_argument(
        "--ollama-model",
        default="gemma3:12b",
        help="Local Ollama model name for --llm-judge (default: gemma3:12b).",
    )
    run_p.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Local Ollama server URL (default: http://localhost:11434).",
    )
    run_p.add_argument(
        "--max-judge-turns",
        type=int,
        default=150,
        help="Max ambiguous turns routed to --llm-judge (default: 150).",
    )
    run_p.add_argument(
        "--no-csv",
        action="store_true",
        help="Do not write turns_scored.csv alongside charts and aggregate reports.",
    )
    run_p.add_argument(
        "--track",
        action="store_true",
        help="Also log this run to gitignored outputs/runs/ and update run_comparison.png.",
    )
    run_p.add_argument(
        "--tag",
        default="",
        help="Optional label for this run when --track is enabled.",
    )

    conv_p = sub.add_parser(
        "convert", help="Convert HTML chat export(s) into chronological .txt transcript(s)."
    )
    conv_p.add_argument(
        "--input",
        required=True,
        help="Path to an .html file, a chat folder, or a parent folder of chat subfolders.",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser()
    output_dir = Path(args.output).expanduser()
    glossary = load_glossary(custom_path=args.glossary)

    print(f"Loading chat from: {input_path}")
    df = load_chat(input_path)
    print(f"Parsed {len(df):,} messages.")

    if args.anonymize:
        df, mapping = anonymize_dataframe(df)
        print(f"Anonymized {len(mapping)} speaker(s).")

    messages_df, turns_df = assign_sessions_and_turns(
        df, session_gap_minutes=args.session_gap, turn_gap_minutes=args.turn_gap
    )
    print(
        f"Segmented into {messages_df['session_id'].nunique():,} sessions "
        f"and {len(turns_df):,} merged text turns."
    )

    if args.fast:
        print("Scoring turns with VADER baseline (--fast mode)...")
        device = None
    else:
        device = select_device()
        print(f"Scoring turns with VADER + RoBERTa + GoEmotions on device='{device}'...")

    scored_turns, emotion_labels = score_turns(
        turns_df,
        fast=args.fast,
        batch_size=args.batch_size,
        device=device,
        glossary=glossary,
        normalize=not args.no_normalize,
    )

    judge_stats = None
    if args.llm_judge:
        print(
            f"Running Level 3 LLM cascade judge ({args.ollama_model}) "
            f"on up to {args.max_judge_turns} ambiguous turns..."
        )
        scored_turns, judge_stats = run_llm_cascade_judge(
            scored_turns,
            model=args.ollama_model,
            glossary=glossary,
            base_url=args.ollama_url,
            max_turns=args.max_judge_turns,
        )
        print(
            f"LLM Judge completed: judged={judge_stats['judged_count']}/{judge_stats['candidate_count']}, "
            f"flipped={judge_stats['flipped_count']} ({judge_stats['flip_rate_pct']:.1f}%), "
            f"failed={judge_stats['failed_count']}"
        )

    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)
    saved_paths = save_outputs(
        output_dir,
        messages_df,
        scored_turns,
        metrics,
        save_turns_csv=not args.no_csv,
    )

    if args.track:
        stage_name = (
            "roberta_llm_judge"
            if args.llm_judge
            else ("vader_fast" if args.fast else ("roberta_norm" if not args.no_normalize else "roberta_raw"))
        )
        rec, run_folder, cmp_graph = save_run_snapshot(
            messages_df,
            scored_turns,
            metrics,
            stage=stage_name,
            tag=args.tag,
            normalize=not args.no_normalize,
            fast=args.fast,
            anonymize=args.anonymize,
            judge_stats=judge_stats,
        )
        print(f"Tracked run '{rec['run_id']}' -> {run_folder}")
        if cmp_graph:
            print(f"Updated comparison graph -> {cmp_graph}")

    print(f"Done! Wrote {len(saved_paths)} files to {output_dir}:")
    for p in saved_paths:
        print(f"  - {p.name}")


def _cmd_convert(args: argparse.Namespace) -> None:
    results = convert_html_to_txt(args.input)
    if not results:
        print(f"No .html files found in {args.input}")
        return
    for r in results:
        print(
            f"Converted {r['label']} ({r['chat_title']}): "
            f"{r['message_count']:,} messages ({r['date_range']}) -> "
            f"{r['output']} ({r['bytes']:,} bytes)"
        )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        _cmd_run(args)
    elif args.command == "convert":
        _cmd_convert(args)


if __name__ == "__main__":
    main()
