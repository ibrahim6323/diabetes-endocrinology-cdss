"""Assemble the Hugging Face Space folder from the project.

Copies the runtime code the Space needs and deliberately leaves out the PDFs and
the built index: the Space downloads the guidelines from nice.org.uk on first
boot, so no NICE content is redistributed through the Space repository.

Run:
    python deploy/build_space.py
    python deploy/build_space.py --out ../my-space
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "deploy" / "hf_space"

# Runtime only. Experiments, tests and evaluation stay in the git repository.
COPY = [
    "config.py",
    "day1_ingestion.py",
    "day2_retrieval.py",
    "day3_generation.py",
    "day4_evaluation_guardrails.py",
    "cdss",
]
SKIP_PARTS = ("__pycache__", ".parse_cache", "chroma")


def wanted(path: Path) -> bool:
    return path.suffix != ".pyc" and not any(p in SKIP_PARTS for p in path.parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    copied = 0
    for entry in COPY:
        source = ROOT / entry
        target = out / entry
        if source.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(source, target,
                            ignore=shutil.ignore_patterns(*SKIP_PARTS, "*.pyc"))
            copied += sum(1 for p in target.rglob("*") if p.is_file())
        elif source.is_file():
            shutil.copy2(source, target)
            copied += 1
        else:
            print(f"  missing, skipped: {entry}")

    # data/pdfs must exist for the manifest write on first boot.
    (out / "data" / "pdfs").mkdir(parents=True, exist_ok=True)
    (out / "data" / "pdfs" / ".gitkeep").write_text("", encoding="utf-8")

    missing = [name for name in ("app.py", "requirements.txt", "README.md")
               if not (out / name).exists()]
    print(f"Space folder: {out}")
    print(f"  copied {copied} runtime files")
    print(f"  PDFs and index deliberately excluded — the Space fetches them on boot")
    if missing:
        print(f"  WARNING: still missing {missing}")
        return 1
    print("  app.py, requirements.txt and README.md present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
