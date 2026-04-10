# PRD-04: Evaluation & Benchmarks

> Module: BORZOI | Priority: P1
> Depends on: PRD-03
> Status: ⬜ Not started

## Objective

Integrate the official evaluation toolkit and generate benchmark reports comparing BORZOI outputs against the MM-UAV paper metrics.

## Context (from paper)

**Paper reference**: §V

Target metrics:

- MOTA
- HOTA
- IDF1
- IDs

## Acceptance Criteria

- [ ] raw tracker outputs can be written in official RGB/IR format
- [ ] evaluation toolkit wrapper exists
- [ ] report compares BORZOI metrics to paper values
- [ ] metric gaps and blockers are documented

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/eval.py` | evaluation wrapper | §V | ~120 |
| `scripts/run_eval.sh` | toolkit helper | §V | ~20 |
| `TRAINING_REPORT.md` | metric comparison report | §V | ~80 |

## Data Requirements

MM-UAV result files and official evaluation toolkit

## Test Plan

Run toolkit on a toy or staged result bundle before the full dataset pass.

## References

- Paper Table II
- MM-UAV Evaluation Toolkit README
