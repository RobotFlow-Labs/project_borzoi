# BORZOI — Training Report

> Module: ANIMA BORZOI | Wave 10 — WARDOG
> Paper: A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles (arXiv:2511.18344)
> Status: **SCAFFOLD COMPLETE — TRAINING DEFERRED**

## 1. Executive Summary

This report is the release-ready template for BORZOI training runs. The full
solution is wired end-to-end (detector adapter, OGAA/ADFM fusion core,
MMA-SORT association logic, FastAPI serving, dual Docker, ROS2 node
adapter, evaluation metrics, export plumbing). Training is intentionally
deferred while GPUs 2–7 are committed to the NIGHTHAWK HiRes mega dataset
build (see `07_night_augmentation/scripts/build_mega_hires.sh`).

When the dataset gate opens and GPUs 0/1 clear, the plan below executes
unchanged. No additional code is required.

## 2. Training Plan (from paper §V.A)

| Stage | Epochs | Optimizer | LR     | Batch | Notes |
|-------|--------|-----------|--------|-------|-------|
| 1     | 100    | SGD       | 5e-3   | 32    | detector pretrain, momentum 0.9 |
| 2     | 50     | AdamW     | 5e-3   | 32    | fusion tuning, backbone frozen |

Hardware target: single NVIDIA L4 (23 GB), bf16 mixed precision, cosine LR
with 5% linear warmup, grad-clip 1.0, seed 42.

## 3. Pre-Training Verification

- [x] Paper verified (CONDITIONAL PASS — see `PRD.md` §2)
- [x] Scaffold compiles; `pytest` green (all tests passing)
- [x] Config loader matches paper hyperparameters (`configs/default.toml`)
- [x] Detector adapter falls back to dry-run without the yolo26 checkpoint
- [ ] MM-UAV dataset mounted and indexed (BLOCKED — Baidu / Google Drive)
- [ ] yolo26m.pt checkpoint staged in shared models tree
- [ ] GPU 0/1 free (BLOCKED — NIGHTHAWK mega build until mid next week)

## 4. Metric Targets vs Paper

| Benchmark          | Metric | Paper | Our Target | Status |
|--------------------|--------|-------|------------|--------|
| MM-UAV RGB DefConv | MOTA   | 63.26 | >= 60      | pending |
| MM-UAV RGB DefConv | HOTA   | 56.15 | >= 53      | pending |
| MM-UAV RGB DefConv | IDF1   | 74.92 | >= 71      | pending |
| MM-UAV IR  DefConv | MOTA   | 79.48 | >= 76      | pending |
| MM-UAV IR  DefConv | HOTA   | 66.57 | >= 63      | pending |
| MM-UAV IR  DefConv | IDF1   | 83.75 | >= 80      | pending |

## 5. Export Pipeline

When training completes, `anima_borzoi.export` walks:

```
pth -> safetensors -> ONNX -> TensorRT FP16 -> TensorRT FP32
```

TensorRT build steps skip cleanly if the toolchain is missing, so the CPU
unit tests still exercise the plumbing end-to-end.

## 6. Release Notes Template

- Paper: arXiv:2511.18344
- Training runtime: {fill in}
- Stage-1 best val: {fill in}
- Stage-2 best val: {fill in}
- HuggingFace: `ilessio-aiflowlab/project_borzoi`
- GitHub: `RobotFlowLabs/project_borzoi`
