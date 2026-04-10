# BORZOI — Design & Implementation TODO

Paper: A Tri-Modal Dataset and Baseline for Tracking UAVs (MM-UAV)
ArXiv: https://arxiv.org/abs/2511.18344
Defense Score: 37/50 | Tier: T1

## Paper Verification

- [x] Read paper fully
- [x] Confirm reference repo exists
- [ ] Run reference repo demo/tests end-to-end
- [x] Identify gaps vs our hardware and stack
- [x] Document: take / skip / adapt
- [x] Verdict: CONDITIONAL PASS / CTO REVIEW

## Architecture Design

- [x] Define input/output interfaces
- [x] Map dependencies to other wave modules
- [x] Choose detector direction: `yolo26` adaptation instead of direct YOLOX reuse
- [x] Design config schema (Pydantic)
- [ ] Draw architecture diagram

## Phase 1 — Bootstrap

- [x] `pyproject.toml` refreshed for bootstrap dependencies
- [x] `src/anima_borzoi/` package upgraded from placeholder state
- [x] Config loading (TOML + Pydantic)
- [x] Dataset manifest and sequence indexing scaffold
- [x] OGAA / ADFM bootstrap modules
- [x] Event-motion embedding and association formulas
- [x] Synthetic test skeletons
- [ ] Docker setup verification

## Phase 2 — Paper Reproduction

- [ ] Acquire MM-UAV dataset
- [ ] Run stage-1 detector pretraining
- [ ] Run stage-2 fusion/alignment tuning
- [ ] Reproduce tracker thresholds from paper
- [ ] Match paper metrics within tolerance
- [ ] Document results in `NEXT_STEPS.md`

## Phase 3 — Hardware Adaptation

- [ ] Wire `yolo26` detector backend
- [ ] Map MM-UAV annotations into ANIMA loaders
- [ ] Port dataset pathing to internal 1.8M UAV corpus
- [ ] MLX inference path
- [ ] CUDA optimization on Vast.ai
- [ ] Live inference tests

## Phase 4 — Integration

- [ ] ROS2 node (topic pub/sub)
- [ ] Simulator bridge (Gazebo)
- [ ] Docker container refinement
- [ ] API endpoints for stack composition
- [ ] Integration tests
- [ ] README finalization
- [ ] Shenzhen demo readiness review
