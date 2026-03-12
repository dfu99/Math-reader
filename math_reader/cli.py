"""Command-line interface for Math Reader.

Usage:
    # Read a PDF aloud
    math-reader read paper.pdf

    # Save to audio file for mobile playback
    math-reader save paper.pdf -o paper.wav

    # Preview the preprocessed text (no TTS)
    math-reader preview paper.pdf

    # Process raw text
    echo "The sum $\\sum_{i=1}^{n} x_i$ converges." | math-reader read -

    # Use high-quality Piper TTS
    math-reader read paper.pdf --backend piper
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from math_reader.pipeline import Pipeline, PipelineConfig
from math_reader.tts.engine import TTSConfig, create_engine


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="math-reader",
        description="Academic paper reader that properly speaks math, abbreviations, and entity names.",
    )
    sub = parser.add_subparsers(dest="command", help="Command to run")

    # --- read ---
    read_p = sub.add_parser("read", help="Read a paper aloud")
    read_p.add_argument("input", help="PDF file path, text file path, or - for stdin")
    read_p.add_argument("--backend", choices=["pyttsx3", "piper"], default="pyttsx3")
    read_p.add_argument("--rate", type=int, default=175, help="Speech rate (words per minute)")
    read_p.add_argument("--voice", help="Voice ID for TTS engine")
    read_p.add_argument("--no-abbrev", action="store_true", help="Disable abbreviation expansion")
    read_p.add_argument("--no-math", action="store_true", help="Disable math conversion")

    # --- save ---
    save_p = sub.add_parser("save", help="Save paper audio to file")
    save_p.add_argument("input", help="PDF file path, text file path, or - for stdin")
    save_p.add_argument("-o", "--output", required=True, help="Output audio file path")
    save_p.add_argument("--backend", choices=["pyttsx3", "piper"], default="pyttsx3")
    save_p.add_argument("--rate", type=int, default=175)
    save_p.add_argument("--voice", help="Voice ID for TTS engine")

    # --- preview ---
    preview_p = sub.add_parser("preview", help="Show preprocessed text without TTS")
    preview_p.add_argument("input", help="PDF file path, text file path, or - for stdin")
    preview_p.add_argument("--no-abbrev", action="store_true")
    preview_p.add_argument("--no-math", action="store_true")

    return parser


def _read_input(input_path: str) -> tuple[str, str]:
    """Returns (content_type, content). content_type is 'pdf', 'text'."""
    if input_path == "-":
        return "text", sys.stdin.read()
    path = Path(input_path)
    if not path.exists():
        print(f"Error: file not found: {input_path}", file=sys.stderr)
        sys.exit(1)
    if path.suffix.lower() == ".pdf":
        return "pdf", str(path)
    return "text", path.read_text(encoding="utf-8")


def _make_pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        expand_abbreviations=not getattr(args, "no_abbrev", False),
        convert_math=not getattr(args, "no_math", False),
    )


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    pipeline_config = _make_pipeline_config(args)
    pipeline = Pipeline(pipeline_config)

    content_type, content = _read_input(args.input)
    if content_type == "pdf":
        result = pipeline.process_pdf(content)
    else:
        result = pipeline.process_text(content)

    if args.command == "preview":
        print(f"=== {result.title} ===\n")
        for i, block in enumerate(result.blocks, 1):
            print(f"[{i}] {block}\n")
        return

    tts_config = TTSConfig(
        backend=getattr(args, "backend", "pyttsx3"),
        rate=getattr(args, "rate", 175),
        voice=getattr(args, "voice", None),
    )
    engine = create_engine(tts_config)

    if args.command == "save":
        output_path = Path(args.output)
        print(f"Processing: {result.title}")
        print(f"Saving to: {output_path}")
        engine.save(result.spoken_text, output_path)
        print(f"Done! Audio saved to {output_path}")

    elif args.command == "read":
        print(f"Reading: {result.title}")
        print("(Press Ctrl+C to stop)\n")
        try:
            for i, block in enumerate(result.blocks, 1):
                print(f"  [{i}/{len(result.blocks)}] {block[:80]}...")
                engine.speak(block)
        except KeyboardInterrupt:
            print("\nStopped.")


if __name__ == "__main__":
    main()
