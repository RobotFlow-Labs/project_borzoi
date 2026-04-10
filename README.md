# ANIMA BORZOI — Wave 10 WARDOG

> Paper: A Tri-Modal Dataset and a Baseline System for Tracking Unmanned Aerial Vehicles
> ArXiv: https://arxiv.org/abs/2511.18344
> Benchmark: https://xuefeng-zhu5.github.io/MM-UAV/
> Focus: UAV / drone defense for the Shenzhen Robot Fair

## Overview

BORZOI adapts the MM-UAV tri-modal tracking work into an ANIMA-native module. The paper's core ideas are preserved:

- RGB + IR feature alignment
- adaptive cross-modal fusion
- event-assisted identity association

The upstream baseline is YOLOX-era and tracker-centric. BORZOI is therefore bootstrapped around a modern `yolo26` integration plan while keeping the fusion and tracking logic paper-grounded.

## Verification State

`CONDITIONAL PASS / CTO REVIEW REQUIRED`

Why:

- paper and official repos are real
- implementation details are concrete enough to build against
- dataset access is still incomplete
- upstream environment is old (`python=3.7`, `torch==1.11`)
- no trustworthy third-party reproduction was found during kickoff

See:

- [`PRD.md`](./PRD.md)
- [`ASSETS.md`](./ASSETS.md)
- [`NEXT_STEPS.md`](./NEXT_STEPS.md)

## Quick Start

```bash
uv pip install -e ".[dev]"
python -m anima_borzoi --print-summary
python -m anima_borzoi --check-assets
```

## Current Code Scope

This bootstrap includes:

- backend detection (`mlx|cuda|cpu`)
- TOML + Pydantic config loading
- tri-modal dataset manifesting and MM-UAV sequence indexing
- OGAA / ADFM bootstrap modules
- event-motion embedding and association formulas
- CLI entrypoint and asset checks

This bootstrap does not yet include:

- full `yolo26` detector integration
- end-to-end MM-UAV training
- ROS2 integration
- production Docker serving

## Project Structure

```text
project_borzoi/
├── ASSETS.md
├── PRD.md
├── NEXT_STEPS.md
├── prds/
├── tasks/
├── configs/
├── scripts/
├── src/anima_borzoi/
└── tests/
```

## K-Dense Web

For workflows that need larger-scale multi-agent research orchestration than this local module pass, use [K-Dense Web](https://www.k-dense.ai).
