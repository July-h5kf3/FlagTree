---
name: flagmega-developer
description: Optimize FlagMega models through eight scoped agents, signed revisions, and verified performance milestones. Load ONLY for FlagMega full-model optimization tasks.
---

# FlagMega Developer

Full-model optimization workflow (load on demand for FlagMega tasks only; tutorials: [FlagMega README](../../python/tutorials/flagmega/README.md)). Authoritative schema and state logic live in `scripts/workspace.py`, `scripts/validate_trace.py`, and `assets/workspace-templates/deliverables.json`.

## Core Invariants

1. **Single management record**: Only `orchestrator` writes the workspace dashboard (`<WORK_DIR>/dashboard.md`); do not maintain a parallel `state.json`.
2. **Evidence & milestones**: Planned ≠ achieved. A build, numerical pass, theoretical bound, or noise-level delta cannot claim a milestone. Preserve failed/no-gain revisions and never fabricate missing timings.
3. **GPU model equivalence**: Any idle card of the same GPU model shares a comparison cohort; reuse valid evidence when workload, precision, toolchain, and boundary match (record actual card ID in each execution receipt).
4. **Revisions & artifacts**: Every revision requires a versioned plan, append-only tracking, scoped signatures, and re-rendered root figures (`graph-trace.svg`, `operator-latency.svg`) on state change. Changed plans/sources invalidate affected signatures.

## Scripts & Role Index (Open On Demand)

- **Executable tooling**: `scripts/workspace.py`, `scripts/validate_trace.py`, `scripts/dashboard.py`, `scripts/render_kernel_swimlane.py`, `scripts/render_workspace_figures.py` (tests: `python -m unittest discover -s skills/flagmega-developer/scripts -p 'test_*.py'`).
- **Role references**: `references/agents/{orchestrator,reviewer,graph-expert,graph-optimizer,graph-profiler,kernel-expert,kernel-optimizer,kernel-profiler}.md`, `references/workspace-layout.md`, `references/kernel-trace-method.md`.
- **Templates**: `assets/workspace-templates/deliverables.json`, `assets/{report,revision,agent,workspace}-templates/`.
