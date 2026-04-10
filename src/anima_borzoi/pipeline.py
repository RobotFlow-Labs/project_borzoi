"""Bootstrap pipeline primitives for BORZOI."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .config import BorzoiConfig
from .fusion import OGAAFusionBlock


class BootstrapTriModalCore(nn.Module):
    """Detector-agnostic tri-modal core used until the full yolo26 adapter lands."""

    def __init__(self, channels: int, alignment_strategy: str, grid_limit: float) -> None:
        super().__init__()
        self.rgb_stem = nn.Conv2d(3, channels, kernel_size=3, padding=1)
        self.ir_stem = nn.Conv2d(1, channels, kernel_size=3, padding=1)
        self.fusion = OGAAFusionBlock(channels=channels, strategy=alignment_strategy, grid_limit=grid_limit)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_features = self.rgb_stem(rgb)
        ir_features = self.ir_stem(ir)
        return self.fusion(rgb_features, ir_features)


@dataclass(slots=True)
class PipelineSummary:
    detector_family: str
    detector_variant: str
    alignment_strategy: str
    stage1_epochs: int
    stage2_epochs: int


def build_summary(config: BorzoiConfig) -> PipelineSummary:
    return PipelineSummary(
        detector_family=config.detector.family,
        detector_variant=config.detector.variant,
        alignment_strategy=config.alignment.strategy,
        stage1_epochs=config.training.stage1.epochs,
        stage2_epochs=config.training.stage2.epochs,
    )
