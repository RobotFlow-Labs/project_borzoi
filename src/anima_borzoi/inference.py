"""Tri-modal inference runner for BORZOI.

The inference layer wires:

1. detector adapter (yolo26, see ``detector.py``)
2. tri-modal fusion core (see ``pipeline.py``)
3. MMA-SORT style association logic (see ``tracker.py``)

into a single per-frame ``step`` call. The association step intentionally
runs on the detector outputs only for bootstrap; the fusion core is kept in
the loop so downstream consumers (ROS2 node, FastAPI serve, eval wrapper)
can reuse a single entrypoint.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from .config import BorzoiConfig
from .detector import Detection, DetectorOutput, Yolo26DetectorAdapter
from .device import DeviceInfo, get_device
from .pipeline import BootstrapTriModalCore
from .tracker import (
    AssociationResult,
    compute_event_motion_embedding,
    hungarian_assign,
    stage_three_distance,
)
from .types import EventMotionEmbedding


@dataclass(slots=True)
class TrackState:
    track_id: int
    last_box: tuple[float, float, float, float]
    last_score: float
    motion: EventMotionEmbedding
    hits: int = 1
    age: int = 0


@dataclass(slots=True)
class FrameOutput:
    frame_index: int
    detections: DetectorOutput
    tracks: list[TrackState]
    association: AssociationResult


def _iou(box_a: tuple[float, float, float, float], box_b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(inter_x2 - inter_x1, 0.0)
    inter_h = max(inter_y2 - inter_y1, 0.0)
    inter = inter_w * inter_h
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


@dataclass
class InferenceRuntime:
    config: BorzoiConfig
    core: BootstrapTriModalCore
    detector: Yolo26DetectorAdapter
    device: DeviceInfo
    tracks: list[TrackState] = field(default_factory=list)
    last_fused_rgb: torch.Tensor | None = None
    last_fused_ir: torch.Tensor | None = None
    _next_id: int = 1

    @classmethod
    def build(cls, config: BorzoiConfig, weights_root: Path | None = None) -> "InferenceRuntime":
        device = get_device()
        core = BootstrapTriModalCore(
            channels=max(config.alignment.channels // 16, 8),
            alignment_strategy=config.alignment.strategy,
            grid_limit=config.alignment.grid_limit,
        ).to(device.torch_device)
        core.eval()
        detector = Yolo26DetectorAdapter(config.detector, weights_root=weights_root)
        detector.load()
        return cls(config=config, core=core, detector=detector, device=device)

    @torch.no_grad()
    def _fuse_features(self, rgb: np.ndarray, ir: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        rgb_tensor = torch.from_numpy(rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        ir_gray = ir if ir.ndim == 2 else ir.mean(axis=-1)
        ir_tensor = torch.from_numpy(ir_gray).float().unsqueeze(0).unsqueeze(0) / 255.0
        rgb_tensor = rgb_tensor.to(self.device.torch_device)
        ir_tensor = ir_tensor.to(self.device.torch_device)
        return self.core(rgb_tensor, ir_tensor)

    def _build_cost_matrix(self, detections: Iterable[Detection]) -> np.ndarray:
        dets = list(detections)
        if not self.tracks or not dets:
            return np.zeros((len(self.tracks), len(dets)), dtype=np.float32)
        cost = np.ones((len(self.tracks), len(dets)), dtype=np.float32)
        for i, track in enumerate(self.tracks):
            for j, det in enumerate(dets):
                iou = _iou(track.last_box, det.xyxy)
                iou_distance = 1.0 - iou
                appearance_distance = 1.0 - det.score
                cost[i, j] = stage_three_distance(
                    iou_distance=iou_distance,
                    appearance_distance=appearance_distance,
                    motion_distance=0.0,
                    iou_threshold=self.config.tracking.iou_threshold,
                    motion_threshold=self.config.tracking.motion_threshold,
                )
        return cost

    def _ingest_matches(
        self,
        detections: list[Detection],
        association: AssociationResult,
        motion: EventMotionEmbedding,
    ) -> None:
        matched_track_indices: set[int] = set()
        for track_idx, det_idx in association.matches:
            det = detections[det_idx]
            track = self.tracks[track_idx]
            track.last_box = det.xyxy
            track.last_score = det.score
            track.hits += 1
            track.age = 0
            track.motion = motion
            matched_track_indices.add(track_idx)

        spawn_threshold = self.config.tracking.new_track_thresh
        for det_idx in association.unmatched_cols:
            det = detections[det_idx]
            if det.score < spawn_threshold:
                continue
            self.tracks.append(
                TrackState(
                    track_id=self._next_id,
                    last_box=det.xyxy,
                    last_score=det.score,
                    motion=motion,
                )
            )
            self._next_id += 1

        # Age only unmatched (lost) tracks — matched tracks stay at age 0.
        for idx, track in enumerate(self.tracks):
            if idx not in matched_track_indices:
                track.age += 1
        self.tracks = [t for t in self.tracks if t.age < 30]

    def step(self, frame_index: int, rgb: np.ndarray, ir: np.ndarray, event: np.ndarray | None) -> FrameOutput:
        fused_rgb, fused_ir = self._fuse_features(rgb, ir)
        # Fused features are exposed via last_fused_* so downstream cost
        # functions or ROS2 consumers can reuse them without re-running the core.
        self.last_fused_rgb = fused_rgb
        self.last_fused_ir = fused_ir
        output = self.detector.detect_pair(rgb, ir)
        primary = output.rgb if output.rgb else output.ir
        motion = (
            compute_event_motion_embedding(event)
            if event is not None
            else EventMotionEmbedding(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        )
        cost = self._build_cost_matrix(primary)
        association = hungarian_assign(cost, max_cost=0.95)
        self._ingest_matches(primary, association, motion)
        return FrameOutput(
            frame_index=frame_index,
            detections=output,
            tracks=list(self.tracks),
            association=association,
        )

    def reset(self) -> None:
        self.tracks.clear()
        self.last_fused_rgb = None
        self.last_fused_ir = None
        self._next_id = 1
