---
name: tle-developer
description: Orchestration skill for TLE kernel authoring, TLE API/IR/lowering changes, and reproducible validation.
---

# TLE Developer

Use for writing/optimizing TLE kernels, implementing TLE API/verifier/lowering features, or fixing TLE regressions. See `references/tle-sources.md` (load `references/tle-flagcx.md` only for distributed/FlagCX tasks).

## Guardrails

1. Do not assume a fixed Python environment or build script name.
2. Wrap TLE-specific edits in native Triton C++ with `#ifdef __TLE__` / `#endif`. Never add `// begin flagtree tle` or `# begin flagtree tle` comment marker blocks, and never add `#ifdef __TLE__` inside `third_party/tle/`.
   - **Enforced by**: `python skills/tle-developer/scripts/check_tle_guards.py --base <ref>`.
3. Always import TLE via `import triton.experimental.tle.language as tle` in Python kernels.
4. Minimum tests for semantic changes: one positive case, one negative contract case, and one regression case.

## Required Task Summary

Validate the task summary with `python skills/tle-developer/scripts/check_tle_summary.py <summary.md>`:
1. Reproducible validation commands and outcomes (explicitly list unrun GPU/C++ checks).
2. Fix / change summary and changed architectural layers.
3. Lessons entry (root cause or constraint learned).
4. Residual risks and follow-ups.
