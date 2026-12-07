#!/usr/bin/env python3
"""Unit tests for check_tle_summary.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tle_summary


class CheckTleSummaryTests(unittest.TestCase):
    def test_complete_and_incomplete_summaries(self) -> None:
        good = (
            "## Change Summary\nAdded builder across Python runtime and C++ header layers.\n"
            "## Validation\nRan `python3 -m unittest` (10 passed); GPU tests unrun.\n"
            "## Lessons\nLoad pure-Python TLE runtime files via importlib.util without triton._C.\n"
            "## Residual Risks\nMLIR C++ full build pending on Linux GPU runner.\n"
        )
        self.assertEqual(check_tle_summary.validate_tle_summary(good), [])
        errs = check_tle_summary.validate_tle_summary("## Summary\nDid stuff.\n")
        self.assertGreaterEqual(len(errs), 3)


if __name__ == "__main__":
    unittest.main()
