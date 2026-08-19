"""Rebuild the production index and run every check, in order.

One command so the reported numbers always come from the same state of the code
and the same index:

    rebuild index -> ingestion self-test -> corpus audit -> leakage audit
    -> regression suite -> held-out test eval -> challenge eval

Run:
    python finalise.py
    python finalise.py --skip-build      # reuse the current index
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARSE_CACHE = ROOT / "experiments" / ".parse_cache"

STEPS = [
    ("Rebuild index", [sys.executable, "day1_ingestion.py", "--self-test"], True),
    ("Corpus data audit", [sys.executable, "-m", "cdss.audit", "--no-parse"], False),
    ("Leakage audit", [sys.executable, "evaluation/leakage_audit.py"], False),
    ("Regression suite", [sys.executable, "tests/test_regression.py"], False),
    ("Coverage unit tests", [sys.executable, "tests/test_coverage.py"], False),
    ("Held-out test evaluation", [sys.executable, "evaluation/run_eval.py",
                                  "--split", "test"], False),
    ("Challenge evaluation", [sys.executable, "evaluation/run_eval.py",
                              "--split", "challenge"], False),
]


def run(title: str, command: list[str]) -> int:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}", flush=True)
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT)
    print(f"[{title}: exit {result.returncode} in {time.perf_counter() - started:.0f}s]",
          flush=True)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    if not args.skip_build and PARSE_CACHE.exists():
        # The parser has changed since these were written; a stale cache would
        # silently reintroduce fixed extraction bugs.
        shutil.rmtree(PARSE_CACHE)
        print(f"cleared parse cache at {PARSE_CACHE}")

    failures = []
    for title, command, is_build in STEPS:
        if is_build and args.skip_build:
            print(f"\n[skipped] {title}")
            continue
        if run(title, command) != 0:
            failures.append(title)

    print(f"\n{'=' * 78}")
    if failures:
        print(f"steps reporting failures: {failures}")
        print("(evaluation steps exit non-zero when a metric misses its threshold — "
              "check the output above before assuming a crash)")
    else:
        print("all steps completed cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
