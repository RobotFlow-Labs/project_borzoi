# PRD-07: Production Hardening

> Module: BORZOI | Priority: P2
> Depends on: PRD-04
> Status: ⬜ Not started

## Objective

Harden BORZOI for operational deployment, export, observability, and release packaging.

## Context (from paper)

The paper demonstrates performance on a single RTX 4090. Production hardening is our responsibility.

## Acceptance Criteria

- [ ] export plan exists for training artifacts and runtime weights
- [ ] latency and memory reporting exist for CUDA and MLX
- [ ] asset/version provenance is captured
- [ ] release notes include benchmark deltas vs paper

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/export.py` | export hooks | ANIMA adaptation | ~100 |
| `scripts/benchmark_runtime.sh` | runtime checks | ANIMA adaptation | ~30 |
| `TRAINING_REPORT.md` | production summary | §V | ~80 |

## Test Plan

Run export smoke tests on a staged checkpoint and collect runtime telemetry.
