# PRD-02: Core Model

> Module: BORZOI | Priority: P0
> Depends on: PRD-01
> Status: ⬜ Not started

## Objective

Implement the detector-agnostic tri-modal fusion core preserving OGAA and ADFM while preparing the detector interface for `yolo26`.

## Context (from paper)

**Paper reference**: §IV.A-§IV.C

Quoted behavior to preserve:

- use two-stream detection for RGB and IR
- align features before fusion
- fuse aligned and raw features adaptively

## Acceptance Criteria

- [ ] OGAA supports `stn` and initial dense-warp bootstrap for the DefConv branch
- [ ] ADFM matches the attention-weighted residual fusion equations
- [ ] forward pass preserves feature shapes
- [ ] detector adapter boundary is explicit for `yolo26`

## Files to Create

| File | Purpose | Paper Ref | Est. Lines |
|------|---------|-----------|-----------|
| `src/anima_borzoi/fusion.py` | OGAA + ADFM implementation | §IV.B-§IV.C | ~150 |
| `src/anima_borzoi/pipeline.py` | detector-agnostic tri-modal core | §IV.A | ~60 |
| `tests/test_fusion.py` | shape and bootstrap checks | — | ~20 |

## Architecture Detail (from paper)

### Inputs

`Xrgb: Tensor[B,C,H,W]`

`Xir: Tensor[B,C,H,W]`

### Outputs

`Xrgb_fused: Tensor[B,C,H,W]`

`Xir_fused: Tensor[B,C,H,W]`

### Algorithm

1. Extract modality-specific features.
2. Align RGB to IR space and IR to RGB space via OGAA.
3. Fuse raw + aligned features per branch with ADFM.
4. Pass fused features to the detector neck / head adapter.

## Dependencies

- `torch`
- `torchvision`

## Data Requirements

Feature tensors from RGB and IR streams; no full dataset dependency for bootstrap tests.

## Test Plan

`uv run pytest tests/test_fusion.py -v`

## References

- Paper Fig. 8, Fig. 9, Fig. 10
- Eq. (1)-(7)
