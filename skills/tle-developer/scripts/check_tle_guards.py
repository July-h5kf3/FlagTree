#!/usr/bin/env python3
"""Enforce TLE developer skill guardrails #3-#5 on added diff lines.

Rules:
1. Forbid adding comment marker blocks ('begin flagtree tle' / 'end flagtree tle').
2. Forbid adding '#ifdef __TLE__' / '#if defined(__TLE__)' guards inside third_party/tle/.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

MARKER_RE = re.compile(r"(?://|#)\s*(?:begin|end)\s+flagtree\s+tle\b", re.IGNORECASE)
TLE_GUARD_RE = re.compile(r"^\s*#\s*(?:ifdef|ifndef)\s+__TLE__\b|^\s*#\s*if\b.*\b__TLE__\b")


def check_unified_diff(diff_text: str) -> list[str]:
    errors: list[str] = []
    current_file = ""
    current_line = 0

    for raw in diff_text.splitlines():
        if raw.startswith("+++ b/"):
            current_file = raw[6:]
            continue
        if raw.startswith("@@ "):
            match = re.search(r"\+(\d+)", raw)
            current_line = int(match.group(1)) if match else 0
            continue
        if raw.startswith("+") and not raw.startswith("+++"):
            if current_file.endswith(".md") or current_file.startswith("skills/"):
                current_line += 1
                continue
            added = raw[1:]
            if MARKER_RE.search(added):
                errors.append(
                    f"{current_file}:{current_line}: forbidden TLE comment marker block; "
                    "use compile-time '#ifdef __TLE__' guards in native Triton C++ instead."
                )
            if current_file.startswith("third_party/tle/") and TLE_GUARD_RE.search(added):
                errors.append(
                    f"{current_file}:{current_line}: do not add '__TLE__' preprocessor guards "
                    "inside third_party/tle/."
                )
            current_line += 1
        elif not raw.startswith("-"):
            current_line += 1
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check git diff against TLE guardrails.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--base", default="upstream/main")
    parser.add_argument("--head", default="HEAD")
    args = parser.parse_args(argv)

    diff_text = subprocess.check_output(
        ["git", "-C", str(args.repo), "diff", "-U0", f"{args.base}...{args.head}"],
        text=True,
        errors="replace",
    )
    errors = check_unified_diff(diff_text)
    for err in errors:
        print(f"[tle-guards] {err}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
