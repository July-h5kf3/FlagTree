#!/usr/bin/env python3
"""Validate TLE task/PR summary markdown covers required sections.

Mechanically enforces the delivery summary contract from skills/tle-developer/SKILL.md
(replaces the recurring failure where summaries omitted Lessons or Residual Risks).
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SECTIONS = (
    ("validation", re.compile(r"validation|command|unittest|pytest|clang\+\+|ninja", re.IGNORECASE),
     "Include reproducible validation commands and outcomes (and list unrun GPU/C++ checks)."),
    ("summary", re.compile(r"summary|fix\s+summary|change", re.IGNORECASE),
     "Include a concise fix/change summary."),
    ("layers", re.compile(r"layer|python\s+api|verifier|lowering|runtime|header|test", re.IGNORECASE),
     "Identify changed architectural layers (or unchanged boundaries)."),
    ("lessons", re.compile(r"\blesson", re.IGNORECASE),
     "Include a Lessons entry capturing the key constraint or root cause."),
    ("risks", re.compile(r"residual\s+risk|\brisk\b|follow[- ]?up|limitation", re.IGNORECASE),
     "Include residual risks / limitations / follow-ups."),
)


def validate_tle_summary(text: str) -> list[str]:
    errors: list[str] = []
    for key, pattern, hint in SECTIONS:
        if not pattern.search(text):
            errors.append(f"Missing '{key}' section: {hint}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate TLE task summary markdown.")
    parser.add_argument("markdown_file", type=Path)
    args = parser.parse_args(argv)

    errors = validate_tle_summary(args.markdown_file.read_text(encoding="utf-8"))
    for err in errors:
        print(f"[tle-summary] {err}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
