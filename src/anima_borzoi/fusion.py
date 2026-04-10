"""Bootstrap OGAA and ADFM modules adapted from the MM-UAV paper."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


def _base_grid(height: int, width: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.linspace(-1.0, 1.0, height, device=device),
        torch.linspace(-1.0, 1.0, width, device=device),
        indexing="ij",
    )
    return torch.stack((x, y), dim=-1)


class DenseOffsetAlignment(nn.Module):
    """Initial dense-warp alignment for the DefConv branch bootstrap."""

    def __init__(self, channels: int, grid_limit: float = 0.25) -> None:
        super().__init__()
        self.grid_limit = grid_limit
        self.offset_head = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, kernel_size=3, padding=1),
            nn.Tanh(),
        )

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        offsets = self.offset_head(torch.cat((source, reference), dim=1)) * self.grid_limit
        grid = _base_grid(source.shape[-2], source.shape[-1], source.device)
        grid = grid.unsqueeze(0).expand(source.shape[0], -1, -1, -1)
        grid = grid + offsets.permute(0, 2, 3, 1)
        return F.grid_sample(source, grid, mode="bilinear", padding_mode="border", align_corners=True)


class STNAlignment(nn.Module):
    """Affine alignment branch based on the paper's STN variant."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(channels, 6)
        nn.init.zeros_(self.fc.weight)
        self.fc.bias.data.copy_(torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]))

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        features = self.localization(torch.cat((source, reference), dim=1)).flatten(1)
        theta = self.fc(features).view(-1, 2, 3)
        grid = F.affine_grid(theta, source.shape, align_corners=True)
        return F.grid_sample(source, grid, mode="bilinear", padding_mode="border", align_corners=True)


@dataclass(slots=True)
class AlignedPair:
    rgb_aligned: torch.Tensor
    ir_aligned: torch.Tensor


class OffsetGuidedAdaptiveAlignment(nn.Module):
    def __init__(self, channels: int, strategy: str = "stn", grid_limit: float = 0.25) -> None:
        super().__init__()
        strategy = strategy.lower()
        if strategy == "stn":
            self.rgb_to_ir = STNAlignment(channels)
            self.ir_to_rgb = STNAlignment(channels)
        else:
            self.rgb_to_ir = DenseOffsetAlignment(channels, grid_limit=grid_limit)
            self.ir_to_rgb = DenseOffsetAlignment(channels, grid_limit=grid_limit)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> AlignedPair:
        return AlignedPair(
            rgb_aligned=self.rgb_to_ir(rgb, ir),
            ir_aligned=self.ir_to_rgb(ir, rgb),
        )


class AdaptiveDynamicFusion(nn.Module):
    """Attention-weighted residual fusion matching the paper's equations."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        hidden = max(channels // 2, 1)
        self.attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels * 2, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels * 2),
            nn.Sigmoid(),
        )

    def forward(self, raw: torch.Tensor, aligned: torch.Tensor) -> torch.Tensor:
        weights = self.attention(torch.cat((raw, aligned), dim=1))
        w_raw, w_aligned = weights.chunk(2, dim=1)
        w_raw = w_raw.unsqueeze(-1).unsqueeze(-1)
        w_aligned = w_aligned.unsqueeze(-1).unsqueeze(-1)
        return raw * w_raw + aligned * w_aligned + raw


class OGAAFusionBlock(nn.Module):
    def __init__(self, channels: int, strategy: str = "stn", grid_limit: float = 0.25) -> None:
        super().__init__()
        self.alignment = OffsetGuidedAdaptiveAlignment(channels, strategy=strategy, grid_limit=grid_limit)
        self.fuse_rgb = AdaptiveDynamicFusion(channels)
        self.fuse_ir = AdaptiveDynamicFusion(channels)

    def forward(self, rgb: torch.Tensor, ir: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aligned = self.alignment(rgb, ir)
        return (
            self.fuse_rgb(rgb, aligned.ir_aligned),
            self.fuse_ir(ir, aligned.rgb_aligned),
        )
