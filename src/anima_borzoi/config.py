"""Typed configuration loading for BORZOI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib


class ProjectSection(BaseModel):
    name: str
    codename: str
    wave: int
    theme: str


class PaperSection(BaseModel):
    title: str
    arxiv_id: str
    benchmark: str
    baseline_repo: str
    evaluation_repo: str


class RuntimeSection(BaseModel):
    backend: str = "auto"
    device_precision: str = "fp32"


class DetectorSection(BaseModel):
    family: str = "yolo26"
    variant: str = "yolo26m"
    checkpoint: str = "yolo26m.pt"
    imgsz: int = 640
    num_classes: int = 1


class AlignmentSection(BaseModel):
    strategy: str = "stn"
    channels: int = 256
    grid_limit: float = 0.25


class TrackingSection(BaseModel):
    track_high_thresh: float = 0.3
    new_track_thresh: float = 0.7
    iou_threshold: float = 0.9
    appearance_threshold: float = 0.2
    motion_threshold: float = 0.2
    event_crop_margin: int = 20


class TrainingStage(BaseModel):
    epochs: int
    optimizer: str
    learning_rate: float
    batch_size: int
    momentum: float | None = None
    augment: bool = True
    freeze_backbone: bool = False


class TrainingSection(BaseModel):
    stage1: TrainingStage
    stage2: TrainingStage


class PathsSection(BaseModel):
    dataset_volume: str
    papers: str
    mm_uav_root: str = ""
    visdrone_root: str = ""
    uavdt_root: str = ""
    dronevehicle_root: str = ""
    seadronessee_root: str = ""
    mega_uav_root: str = ""


class BorzoiConfig(BaseModel):
    project: ProjectSection
    paper: PaperSection
    runtime: RuntimeSection
    detector: DetectorSection
    alignment: AlignmentSection
    tracking: TrackingSection
    training: TrainingSection
    paths: PathsSection

    @property
    def is_yolo26(self) -> bool:
        return self.detector.family.lower() == "yolo26"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_toml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


def load_config(path: str | Path | None = None) -> BorzoiConfig:
    root = Path(__file__).resolve().parents[2]
    default_path = root / "configs" / "default.toml"
    base = load_toml(default_path)

    if path is None:
        return BorzoiConfig.model_validate(base)

    override = load_toml(path)
    merged = _deep_merge(base, override)
    return BorzoiConfig.model_validate(merged)
