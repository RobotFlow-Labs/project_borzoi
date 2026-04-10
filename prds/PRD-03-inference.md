# PRD-03: Inference Pipeline

> Module: BORZOI | Priority: P0
> Depends on: PRD-02
> Status: ⬜ Not started

## Objective

Create a BORZOI inference entrypoint that loads config, checks asset readiness, runs the bootstrap fusion path, and exposes a stable interface for future `yolo26` detector wiring.

## Context (from paper)

**Paper reference**: §IV.A, §V.A

The detector produces modality-specific detections which are then passed to the tracking stage.

## Acceptance Criteria

- [ ] CLI exists for summary, asset check, and MM-UAV scan
- [ ] backend resolution works for `mlx|cuda|cpu`
- [ ] pipeline summary reports paper-backed stage settings
- [ ] future detector adapter slot is explicit

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/cli.py` | CLI entrypoint | §IV.A | ~50 |
| `src/anima_borzoi/device.py` | backend selection | ANIMA adaptation | ~40 |
| `src/anima_borzoi/__main__.py` | `python -m anima_borzoi` | — | ~5 |

## Dependencies

- `torch`
- `pydantic`

## Data Requirements

Config and optional dataset root; full inference on MM-UAV is deferred.

## Test Plan

`python -m anima_borzoi --print-summary`

## References

- Paper §V.A
- project dual-compute requirement
