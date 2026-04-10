"""Shared typed structures for BORZOI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class TriModalFramePaths:
    rgb: Path
    ir: Path
    event: Path | None = None


@dataclass(slots=True)
class SequencePaths:
    root: Path
    rgb_dir: Path
    ir_dir: Path
    event_dir: Path | None
    gt_rgb: Path | None
    gt_ir: Path | None


@dataclass(slots=True)
class EventMotionEmbedding:
    non_background_pixels: float
    mean_x: float
    std_x: float
    mean_y: float
    std_y: float
    range_x: float
    range_y: float

    def as_tuple(self) -> tuple[float, float, float, float, float, float, float]:
        return (
            self.non_background_pixels,
            self.mean_x,
            self.std_x,
            self.mean_y,
            self.std_y,
            self.range_x,
            self.range_y,
        )
