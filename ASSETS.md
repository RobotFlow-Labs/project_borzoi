# BORZOI — Asset Manifest

## Paper

- Title: A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles
- ArXiv: `2511.18344`
- Authors: Tianyang Xu, Jinjie Gu, Xuefeng Zhu, Xiao-Jun Wu, Josef Kittler

## Status

`ALMOST`

The paper, baseline repo, and evaluation toolkit are real. The blocker is asset readiness rather than method existence.

## Pretrained Weights

| Model | Size | Source | Path on Server | Status |
|-------|------|--------|----------------|--------|
| `yolo26m.pt` | TBD | internal / Ultralytics-compatible `yolo26` checkpoint | `/Volumes/AIFlowDev/RobotFlowLabs/models/yolo26/yolo26m.pt` | MISSING |
| MM-UAV stage-1 detector weights | TBD | upstream benchmark training output | not available locally | MISSING |
| MM-UAV stage-2 fusion weights | TBD | upstream benchmark training output | not available locally | MISSING |
| DeepSORT-style ReID backbone | TBD | upstream BoT-SORT/FastReID-style dependency | not available locally | MISSING |

## Datasets

| Dataset | Size | Split | Source | Path | Status |
|---------|------|-------|--------|------|--------|
| MM-UAV | ~400 GB extracted | `1200 train / 121 test` per paper | Baidu Disk, Google Drive pending | not present locally | MISSING |
| 1.8M Mega UAV | internal | train/val/test TBD | internal | not detected in shallow scan | MISSING |
| VisDrone | existing shared staging copy | staging | shared volume | `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone` | DONE |
| UAVDT | TBD | train/test | public | not detected in shallow scan | MISSING |
| DroneVehicle | TBD | train/val/test | public | not detected in shallow scan | MISSING |
| SeaDronesSee | TBD | train/val/test | public | not detected in shallow scan | MISSING |

## Hyperparameters From Paper

| Param | Value | Paper Section |
|-------|-------|---------------|
| detector family | YOLOX | §V.A |
| input RGB size | `640x640` | §V.A |
| input IR size | `640x640` after resize | §V.A |
| stage-1 epochs | `100` | §V.A |
| stage-2 epochs | `50` | §V.A |
| stage-1 optimizer | SGD | §V.A |
| stage-1 lr | `5e-3` | §V.A |
| stage-1 momentum | `0.9` | §V.A |
| stage-1 batch size | `32` | §V.A |
| stage-2 optimizer | AdamW | §V.A |
| stage-2 lr | `5e-3` | §V.A |
| stage-2 batch size | `32` | §V.A |
| inference confidence threshold | `0.3` | §V.B |
| tracker IoU threshold | `0.9` | §V.B |
| appearance threshold | `0.2` | §V.B |
| motion threshold | `0.2` | §V.B |
| new track threshold | `0.7` | §V.B |

## Expected Metrics From Paper

| Benchmark | Metric | Paper Value | Our Target |
|-----------|--------|-------------|-----------|
| MM-UAV RGB (DefConv) | MOTA | 63.26 | >= 60 in reproduction pass |
| MM-UAV RGB (DefConv) | HOTA | 56.15 | >= 53 in reproduction pass |
| MM-UAV RGB (DefConv) | IDF1 | 74.92 | >= 71 in reproduction pass |
| MM-UAV IR (DefConv) | MOTA | 79.48 | >= 76 in reproduction pass |
| MM-UAV IR (DefConv) | HOTA | 66.57 | >= 63 in reproduction pass |
| MM-UAV IR (DefConv) | IDF1 | 83.75 | >= 80 in reproduction pass |
| MM-UAV RGB (STN) | MOTA | 63.08 | >= 60 in reproduction pass |
| MM-UAV IR (STN) | MOTA | 79.91 | >= 76 in reproduction pass |

## Verification Notes

- Public count mismatch:
  - paper text says `1321` total sequences
  - benchmark README says `1301`
- Public dataset availability is partial:
  - Baidu Disk available
  - Google Drive pending
- Shared volume only exposed `VisDrone` during the initial shallow scan.
