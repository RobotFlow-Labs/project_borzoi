"""Stage-1 training entrypoint (detector pretrain).

GPUs are currently committed to NIGHTHAWK. This script stays safe to run on
CPU for wiring validation and expands into a full detector pretrain once the
asset + dataset gates open.
"""

from __future__ import annotations

import argparse

import torch

from anima_borzoi.config import load_config
from anima_borzoi.pipeline import BootstrapTriModalCore
from anima_borzoi.training import (
    configure_stage,
    describe_plan,
    placeholder_loss,
    training_step,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--steps", type=int, default=2, help="Wiring validation only")
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    plan = describe_plan(config)
    print(f"[borzoi-stage1] plan={plan['stage1']}")

    device = torch.device(args.device)
    model = BootstrapTriModalCore(
        channels=args.channels,
        alignment_strategy=config.alignment.strategy,
        grid_limit=config.alignment.grid_limit,
    ).to(device)

    artifacts = configure_stage(model, config.training.stage1, steps_per_epoch=args.steps, name="stage1")

    for step in range(args.steps):
        rgb = torch.randn(1, 3, 32, 32, device=device)
        ir = torch.randn(1, 1, 32, 32, device=device)
        loss = training_step(model, rgb, ir, placeholder_loss, artifacts)
        print(f"[borzoi-stage1] step={step} loss={loss:.4f}")


if __name__ == "__main__":
    main()
