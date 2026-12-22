"""Command line interface."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Investigate a question across local documents.")
    parser.add_argument("question", nargs="*", help="Question to investigate")
    parser.add_argument(
        "--data-dir",
        default=os.getenv("DOC_AGENT_DATA_DIR", "data/sample_docs"),
        help="Folder containing .txt, .md, or .pdf files",
    )
    parser.add_argument("--max-searches", type=int, default=None, help="Search-loop budget")
    args = parser.parse_args()

    if not os.getenv("GOOGLE_API_KEY"):
        print("Set GOOGLE_API_KEY in .env before running the agent.", file=sys.stderr)
        raise SystemExit(2)

    os.environ["DOC_AGENT_DATA_DIR"] = str(Path(args.data_dir))
    question = " ".join(args.question).strip() if args.question else input("Question: ").strip()
    if not question:
        parser.error("Provide a question or enter one when prompted.")

    from .agent import run_question

    try:
        print(run_question(question, max_searches=args.max_searches))
    except Exception as exc:
        print(f"Agent error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
