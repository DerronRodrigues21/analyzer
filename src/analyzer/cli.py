"""Command-line interface for the analyzer pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from analyzer.dynamics import compute_dynamics
from analyzer.parser import convert_html_to_txt, load_chat
from analyzer.preprocess import anonymize_dataframe, assign_sessions_and_turns
from analyzer.sentiment import score_turns, select_device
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
        "--no-csv",
        action="store_true",
        help="Do not write turns_scored.csv alongside charts and aggregate reports.",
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
        turns_df, fast=args.fast, batch_size=args.batch_size, device=device
    )

    metrics = compute_dynamics(messages_df, scored_turns, emotion_labels)
    saved_paths = save_outputs(
        output_dir,
        messages_df,
        scored_turns,
        metrics,
        save_turns_csv=not args.no_csv,
    )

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
