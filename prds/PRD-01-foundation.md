# PRD-01: Foundation & Config

> Module: BORZOI | Priority: P0
> Depends on: None
> Status: ⬜ Not started

## Objective

Create the typed project skeleton, config system, dataset manifest, and MM-UAV indexing layer needed for every subsequent BORZOI milestone.

## Context (from paper)

The paper defines a tri-modal UAV tracking system spanning RGB, IR, and event data, plus explicit training and inference settings.

**Paper reference**: §V.A "Implementation Details"

Key facts to preserve:

- RGB `640x360` and IR `640x512` are resized to `640x640`
- MM-UAV uses tri-modal sequence directories with RGB/IR/Event plus modality-specific tracking annotations

## Acceptance Criteria

- [ ] Typed TOML config loader exists
- [ ] Asset status checker reports dataset readiness
- [ ] MM-UAV sequence scanner returns valid sequence metadata
- [ ] `pytest` coverage exists for config and indexing

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/config.py` | typed config loader | §V.A | ~120 |
| `src/anima_borzoi/data.py` | dataset discovery and indexing | §III, §V.A | ~80 |
| `configs/default.toml` | default ANIMA config | §V.A | ~60 |
| `ASSETS.md` | asset manifest | §III, §V | ~70 |

## Architecture Detail (from paper)

### Inputs

`rgb_frame`, `ir_frame`, `event_frame`, sequence metadata, modality-specific GT

### Outputs

typed config, dataset inventory, sequence index

## Dependencies

- `pydantic`
- `scipy`
- `tomli` for Python `<3.11`

## Data Requirements

MM-UAV, VisDrone, UAVDT, internal 1.8M UAV dataset

## Test Plan

`uv run pytest tests/test_config.py tests/test_data.py -v`

## References

- Paper §III "MM-UAV Benchmark"
- Paper §V.A "Implementation Details"
- Benchmark README
