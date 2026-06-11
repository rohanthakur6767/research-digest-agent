#!/usr/bin/env python3
"""Research Digest Agent — CLI entry point.

Examples:
  python run.py --folder samples/inputs --topic "remote work" --out samples/outputs
  python run.py --folder samples/inputs --llm --threshold 0.8
  python run.py --urls samples/urls.txt --topic "remote work" --llm --out samples/outputs_live
"""
from __future__ import annotations

import argparse
import os
import sys

from src.pipeline import run


def _load_dotenv(path: str = ".env") -> None:
    """Minimal .env loader (no external dependency)."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())


def _read_urls(path: str) -> list[str]:
    with open(path, "r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip() and not ln.lstrip().startswith("#")]


def main(argv=None) -> int:
    _load_dotenv()
    p = argparse.ArgumentParser(description="Autonomous research digest agent.")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--folder", help="folder of local .txt/.html files")
    group.add_argument("--urls", help="text file with one URL per line")
    p.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    p.add_argument("--topic", default="(unspecified)", help="topic label for the digest")
    p.add_argument("--llm", action="store_true",
                   help="use the LLM engine if OPENAI_API_KEY is present")
    p.add_argument("--threshold", type=float, default=0.4,
                   help="grouping similarity threshold 0-1 (higher = stricter, default 0.4)")
    p.add_argument("--claims-per-source", type=int, default=5,
                   help="max claims to extract per source (default 5)")
    args = p.parse_args(argv)

    try:
        if args.urls:
            urls = _read_urls(args.urls)
            if not urls:
                print("[error] no URLs found in file", file=sys.stderr)
                return 2
            run(urls=urls, out_dir=args.out, topic=args.topic, use_llm=args.llm,
                threshold=args.threshold, claims_per_source=args.claims_per_source)
        else:
            run(folder=args.folder, out_dir=args.out, topic=args.topic, use_llm=args.llm,
                threshold=args.threshold, claims_per_source=args.claims_per_source)
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
