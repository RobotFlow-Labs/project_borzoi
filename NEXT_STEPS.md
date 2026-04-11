# BORZOI — Execution Ledger

Resume rule: Read this file COMPLETELY before writing any code.
This project covers exactly ONE paper: A Tri-Modal Dataset and Baseline for Tracking UAVs (MM-UAV).

## 1. Working Rules

- Work only inside `project_borzoi/`
- This wave has 33 parallel projects, 33 papers, 33 agents
- Prefix every commit with `[BORZOI]`
- Stage only `project_borzoi/` files
- Do NOT start dataset downloads until download gate is opened
- VERIFY THE PAPER BEFORE BUILDING ANYTHING

## 2. The Paper

- **Title**: A Tri-Modal Dataset and Baseline for Tracking UAVs (MM-UAV)
- **Date**: 2026-04-10
- **ArXiv**: https://arxiv.org/abs/2511.18344
- **Repo**: https://xuefeng-zhu5.github.io/MM-UAV/
- **Compute**: GPU-NEED
- **Defense Score**: 37/50
- **Verification status**: CONDITIONAL PASS / CTO REVIEW

## 3. Datasets

### Required for this paper

| Dataset | Size | URL | Format | Phase Needed |
|---------|------|-----|--------|-------------|
| 1.8M Mega UAV | ~1.8M imgs | Internal | YOLO-style | Phase 2-3 |
| MM-UAV | ~400 GB extracted | Baidu Disk / Google Drive pending | MOT + SOT GT | Phase 2 |
| VisDrone | ~10K imgs | github.com/VisDrone | COCO / UAV imagery | Phase 2 |
| UAVDT | ~80K frames | uavdt.github.io | MOT | Phase 2 |
| DroneVehicle | public | public | cross-modal | Phase 3 |
| SeaDronesSee | public | public | maritime | Phase 3 |

### Shared volume status

- Found:
  - `/Volumes/AIFlowDev/RobotFlowLabs/datasets/wave10_staging/visdrone`
- Not found in shallow scan:
  - `MM-UAV`
  - `UAVDT`
  - `DroneVehicle`
  - `SeaDronesSee`
  - `1.8M Mega UAV`

### Download gate

`bash scripts/download_data.sh`

Current script is a check-first manifest helper only. Do not enable network downloads until the dataset gate is explicitly opened.

## 4. Hardware

- **Mac Studio M-series**: MLX development
- **GPU Server (Vast.ai)**: CUDA training
- **ZED 2i**: Stereo perception
- **Unitree L2 LiDAR**: 3D fusion

## 5. Infrastructure

- **Datasets**: `/Volumes/AIFlowDev/RobotFlowLabs/datasets/`
- **ROS2 Bridge**: `anima-ros2-bridge`
- **Simulator**: `anima-Ros2-Gazebo` (`docker compose up`)
- **GPU Server**: Vast.ai RTX 4090

## 6. Active Execution Backlog

- [x] Read paper completely
- [x] Check reference repo exists
- [ ] Run reference repo end-to-end
- [x] Verify reported metrics are plausible
- [x] Check for independent reproductions
- [x] Identify required datasets
- [x] Check shared dataset volume for existing data
- [x] Refresh `download_data.sh` as a check-first gate
- [x] Design module architecture (refresh `PRD.md`)
- [x] Generate `ASSETS.md`
- [x] Generate ANIMA PRD suite in `prds/`
- [x] Generate task suite in `tasks/`
- [x] Implement Phase 1 bootstrap scaffold
- [x] Implement PRD-02 core model (detector adapter, dataloader, training scaffolds)
- [x] Implement PRD-03 inference runtime + stream predictor
- [x] Implement PRD-04 eval metrics (MOTA/IDF1/HOTA/IDs + paper deltas)
- [x] Implement PRD-05 FastAPI serving + dual Docker + anima_module.yaml
- [x] Implement PRD-06 ROS2 node adapter (rclpy optional) + launch description
- [x] Implement PRD-07 export pipeline (pth/safetensors/ONNX/TensorRT shim)
- [x] Add hero page (assets/hero.html + hero.png) with ANIMA brand colors
- [ ] Implement Phase 2: reproduce on MM-UAV / reference dataset (BLOCKED — GPU queue busy with NIGHTHAWK mega build)
- [ ] Implement Phase 3: adapt to our hardware and internal UAV data
- [ ] Implement Phase 4: integration (ROS2 + Simulator + Docker live)

## 7. Red Flags For CTO Review

1. Public sequence-count inconsistency:
   - paper says `1321`
   - benchmark README says `1301`
2. Dataset access is incomplete outside Baidu Disk.
3. Upstream training stack is old:
   - `python=3.7`
   - `torch==1.11`
   - YOLOX / BoT-SORT conventions
4. No credible third-party reproduction was found during kickoff.
5. Shared dataset volume is not ready for a full reproduction pass.

## 8. Session Log

| Date | Agent | What happened | Next |
|------|-------|---------------|------|
| 2026-04-10 | ANIMA Research Agent | Project scaffolded, mandatory docs created | Read paper, verify, clone repo |
| 2026-04-10 | Codex BORZOI | Verified paper/site/repos, documented red flags, generated PRD/task suite, implemented bootstrap scaffold adapted toward `yolo26` | Acquire missing datasets, wire `yolo26` detector backend, reproduce stage-1 then stage-2 training |
| 2026-04-11 | Claude Opus 4.6 (anima-autopilot) | Implemented PRD-02..PRD-07 in 5 small commits (detector adapter + dataloader + training scaffolds, tri-modal inference runtime, MOTA/IDF1/HOTA metrics, FastAPI serve + dual Docker, ROS2 node + export + hero). 26/26 tests green. No training run (GPUs committed to NIGHTHAWK mega build). | Wait for GPU window, acquire MM-UAV dataset, run stage-1/stage-2 training, push weights to HF |
