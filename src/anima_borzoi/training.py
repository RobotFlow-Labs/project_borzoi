"""Two-stage training scaffolds for BORZOI.

The MM-UAV paper defines a two-stage training schedule in §V.A:

Stage 1: 100 epochs, SGD(lr=5e-3, momentum=0.9), batch 32 — detector pretrain
Stage 2: 50  epochs, AdamW(lr=5e-3), batch 32, freeze backbone — fusion tuning

These scaffolds construct the optimizer, LR schedule, and a single training
step. The full training loop is intentionally kept short (no data loop, no
logging backends) because the GPUs are currently committed to NIGHTHAWK and
the dataset gate is still closed. When the gate opens, the inner loop can be
extended without touching the optimizer/schedule plumbing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
from torch import nn
from torch.optim import AdamW, Optimizer, SGD
from torch.optim.lr_scheduler import LambdaLR

from .config import BorzoiConfig, TrainingStage


@dataclass(slots=True)
class StageArtifacts:
    optimizer: Optimizer
    scheduler: LambdaLR
    name: str
    steps_per_epoch: int


def _warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step) / float(max(warmup_steps, 1))
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(parameters: Iterable[nn.Parameter], stage: TrainingStage) -> Optimizer:
    params = list(parameters)
    if stage.optimizer.lower() == "sgd":
        return SGD(params, lr=stage.learning_rate, momentum=stage.momentum or 0.9)
    if stage.optimizer.lower() == "adamw":
        return AdamW(params, lr=stage.learning_rate, weight_decay=1e-4)
    raise ValueError(f"Unsupported optimizer: {stage.optimizer}")


def build_scheduler(optimizer: Optimizer, stage: TrainingStage, steps_per_epoch: int) -> LambdaLR:
    total_steps = max(stage.epochs * steps_per_epoch, 1)
    warmup = max(total_steps // 20, 1)
    return LambdaLR(optimizer, lr_lambda=lambda step: _warmup_cosine(step, warmup, total_steps))


def configure_stage(
    model: nn.Module,
    stage: TrainingStage,
    steps_per_epoch: int,
    name: str,
) -> StageArtifacts:
    if stage.freeze_backbone:
        fusion = getattr(model, "fusion", None)
        if fusion is None:
            raise AttributeError(
                "freeze_backbone=True requires the model to expose a 'fusion' "
                "submodule that stays trainable (stage 2 paper spec)."
            )
        for param in model.parameters():
            param.requires_grad_(False)
        for param in fusion.parameters():
            param.requires_grad_(True)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = build_optimizer(trainable, stage)
    scheduler = build_scheduler(optimizer, stage, steps_per_epoch)
    return StageArtifacts(optimizer=optimizer, scheduler=scheduler, name=name, steps_per_epoch=steps_per_epoch)


def training_step(
    model: nn.Module,
    rgb: torch.Tensor,
    ir: torch.Tensor,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    artifacts: StageArtifacts,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    artifacts.optimizer.zero_grad(set_to_none=True)
    fused_rgb, fused_ir = model(rgb, ir)
    loss = loss_fn(fused_rgb, fused_ir)
    loss.backward()
    nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.grad is not None],
        max_norm=grad_clip,
    )
    artifacts.optimizer.step()
    artifacts.scheduler.step()
    return float(loss.detach().cpu())


def placeholder_loss(fused_rgb: torch.Tensor, fused_ir: torch.Tensor) -> torch.Tensor:
    return fused_rgb.abs().mean() + fused_ir.abs().mean()


def describe_plan(config: BorzoiConfig) -> dict[str, dict[str, float | int | str]]:
    return {
        "stage1": {
            "epochs": config.training.stage1.epochs,
            "optimizer": config.training.stage1.optimizer,
            "lr": config.training.stage1.learning_rate,
            "batch_size": config.training.stage1.batch_size,
        },
        "stage2": {
            "epochs": config.training.stage2.epochs,
            "optimizer": config.training.stage2.optimizer,
            "lr": config.training.stage2.learning_rate,
            "batch_size": config.training.stage2.batch_size,
            "freeze_backbone": config.training.stage2.freeze_backbone,
        },
    }
