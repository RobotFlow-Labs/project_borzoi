# BORZOI — MM-UAV Implementation PRD

> Module: BORZOI | Wave: 10 WARDOG | Status: Bootstrap in progress
> Paper: "A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles" (`arXiv:2511.18344`)
> Primary adaptation: replace the paper's YOLOX-era detector stack with a `yolo26`-anchored ANIMA implementation while preserving the paper's tri-modal alignment, fusion, and event-assisted association logic.

## 1. Executive Summary

BORZOI operationalizes the MM-UAV paper as an ANIMA module for UAV defense. The paper is real, the dataset and evaluation toolkit are public-facing, and the baseline method is concrete enough to build from. However, this is not a clean turnkey reproduction: the released stack is still tied to `python=3.7`, `torch==1.11`, YOLOX/BoT-SORT conventions, the public dataset download story is incomplete outside Baidu Disk, and no credible independent reproduction was found at kickoff.

Because of that, BORZOI is proceeding as a verified-but-red-flagged module:

- We keep the paper's core ideas:
  - tri-modal RGB/IR/Event input organization
  - Offset-Guided Adaptive Alignment (OGAA)
  - Adaptive Dynamic Fusion Module (ADFM)
  - event-assisted MMA-SORT association logic
- We do not mirror the upstream codebase directly.
- We build an ANIMA-native scaffold centered on `yolo26` naming and interfaces, with dual-compute discipline (`mlx|cuda|cpu`) and clear room for later reproduction on full assets.

## 2. Verification Verdict

### Verdict

`CONDITIONAL PASS / CTO REVIEW REQUIRED`

The paper is usable for module bootstrapping and future reproduction work, but it has material execution risks that must remain visible in planning and reporting.

### Verified Facts

- The paper exists on arXiv and has a coherent methodology.
- The official benchmark site exists: [MM-UAV](https://xuefeng-zhu5.github.io/MM-UAV/).
- The benchmark repo exists: [MM-UAV-Benchmark](https://github.com/JJGU2291/MM-UAV-Benchmark).
- The evaluation toolkit exists: [MM-UAV-Evaluation-ToolKit](https://github.com/JJGU2291/MM-UAV-Evaluation-ToolKit).
- The paper provides concrete implementation details:
  - detector backbone/FPN/head follow YOLOX
  - RGB and IR are resized to `640x640`
  - two-stage training: `100` epochs pretrain + `50` epochs fusion/alignment tuning
  - stage 1 optimizer: `SGD`, lr `5e-3`, momentum `0.9`, batch `32`
  - stage 2 optimizer: `AdamW`, lr `5e-3`, batch `32`
  - runtime target: single `RTX 4090`
- The reported numbers are plausible relative to the comparison table:
  - RGB DefConv: `MOTA 63.26`, `HOTA 56.15`, `IDF1 74.92`, `IDs 159`
  - IR DefConv: `MOTA 79.48`, `HOTA 66.57`, `IDF1 83.75`, `IDs 131`
  - RGB STN: `MOTA 63.08`, `HOTA 56.43`, `IDF1 74.99`, `IDs 151`
  - IR STN: `MOTA 79.91`, `HOTA 66.81`, `IDF1 84.62`, `IDs 138`

### Red Flags

1. Dataset availability is incomplete.
   - The website says Google Drive "will be released soon".
   - The benchmark README points primarily to Baidu Disk.
   - The dataset is large (`~400 GB`) and not mirrored in our shared volume at kickoff.
2. There is a public inconsistency in sequence count.
   - Paper text: `1321` sequences.
   - Benchmark README: `1301` sequences.
3. The released baseline is not aligned with our production stack.
   - Upstream environment: `python=3.7`, `torch==1.11`, YOLOX/BoT-SORT conventions.
   - BORZOI target stack: `yolo26`, ANIMA packaging, dual backend expectations.
4. No independent reproduction was found during kickoff.
   - We found the paper and official repos.
   - We did not find a credible third-party reproduction report or benchmark replication.
5. Shared dataset volume is incomplete from this project's perspective.
   - Found: `VisDrone`
   - Not found in the shallow scan: `UAVDT`, `DroneVehicle`, `SeaDronesSee`, `MM-UAV`, `1.8M Mega UAV`

## 3. What We Take / Skip / Adapt

### Take

- Tri-modal detection/tracking problem framing
- RGB/IR feature-level alignment and fusion
- Event-based motion embedding for association
- Paper metrics and evaluation structure
- Two-stage training schedule concept

### Skip

- Direct dependence on the original YOLOX-era codebase layout
- Any assumption that upstream dataset access is immediately reproducible
- Full BoT-SORT / FastReID stack as a hard dependency for bootstrap

### Adapt

- `YOLOX -> yolo26` detector family naming and integration plan
- bootstrap modules that preserve paper interfaces while remaining ANIMA-native
- dual-compute plumbing (`mlx|cuda|cpu`) and explicit backend-aware config
- dataset manifesting against our shared volume and internal UAV datasets

## 4. Scope for This Initial Stage

This initial stage is intentionally limited to:

- paper verification and risk capture
- build-manual generation (`ASSETS.md`, `prds/`, `tasks/`)
- initial code scaffold for:
  - config loading
  - tri-modal dataset discovery/indexing
  - OGAA/ADFM bootstrap modules
  - event-motion embedding and association formulas
  - CLI and asset checks

This stage does **not** claim:

- full paper reproduction
- confirmed MM-UAV dataset access
- matched benchmark metrics
- completed ROS2 or production deployment

## 5. Document Map

- Asset manifest: [`ASSETS.md`](./ASSETS.md)
- Execution ledger: [`NEXT_STEPS.md`](./NEXT_STEPS.md)
- PRD suite index: [`prds/README.md`](./prds/README.md)
- Task index: [`tasks/INDEX.md`](./tasks/INDEX.md)

## 6. Initial Architecture

### Inputs

- RGB frame
- IR frame
- Event crop or event frame statistics

### Detection-stage design

- Two-stream detector concept retained from the paper
- BORZOI bootstrap keeps the fusion path independent from the detector family
- `yolo26` integration is represented in config and PRDs, with detector-specific wiring deferred to PRD-02 implementation work

### Tracking-stage design

- Appearance cues remain a tracker input
- Event motion embedding follows the paper's 7D statistic vector
- Association logic preserves the paper's three-stage distance structure

## 7. Success Criteria for the Current Milestone

- Paper verification completed and documented with explicit risks
- Full ANIMA PRD suite generated and internally consistent
- Task breakdown generated for the full module
- Placeholder scaffold replaced by paper-grounded bootstrap code
- Project can be handed to later implementation passes without re-reading the paper from zero
