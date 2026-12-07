#!/usr/bin/env python3
"""Unit tests for check_tle_guards.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_tle_guards


class CheckTleGuardsTests(unittest.TestCase):
    def test_allows_ifdef_outside_third_party_tle(self) -> None:
        diff = (
            "+++ b/lib/Dialect/Triton/IR/Ops.cpp\n"
            "@@ -10,0 +11,3 @@\n"
            "+#ifdef __TLE__\n"
            "+enableTle();\n"
            "+#endif\n"
        )
        self.assertEqual(check_tle_guards.check_unified_diff(diff), [])

    def test_rejects_comment_markers_and_inner_tle_guards(self) -> None:
        diff = (
            "+++ b/include/triton/Dialect/Triton/IR/TritonOps.td\n"
            "@@ -1,0 +2,2 @@\n"
            "+// begin flagtree tle\n"
            "+// end flagtree tle\n"
            "+++ b/third_party/tle/lib/Lower.cpp\n"
            "@@ -5,0 +6,1 @@\n"
            "+#ifdef __TLE__\n"
            "+++ b/python/triton/compiler/code_generator.py\n"
            "@@ -1,0 +2,1 @@\n"
            "+# begin flagtree tle\n"
        )
        errs = check_tle_guards.check_unified_diff(diff)
        self.assertEqual(len(errs), 4)


if __name__ == "__main__":
    unittest.main()
