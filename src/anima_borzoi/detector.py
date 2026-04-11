"""yolo26 detector adapter for BORZOI.

This module isolates the detector boundary so the OGAA+ADFM fusion core can
stay detector-agnostic. The adapter accepts raw RGB/IR frames, delegates to a
yolo26 checkpoint when available, and returns paper-shaped detection records.

The upstream MM-UAV baseline is pinned to the YOLOX family. BORZOI targets
yolo26 instead, but we keep the interface identical so the tracker (see
``tracker.py``) does not have to care which detector produced the boxes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DetectorSection


@dataclass(slots=True)
class Detection:
    xyxy: tuple[float, float, float, float]
    score: float
    class_id: int = 0
    modality: str = "rgb"


@dataclass(slots=True)
class DetectorOutput:
    rgb: list[Detection] = field(default_factory=list)
    ir: list[Detection] = field(default_factory=list)


class Yolo26DetectorAdapter(nn.Module):
    """Thin adapter around an ultralytics-compatible yolo26 checkpoint.

    The adapter only imports ultralytics lazily because full model weights
    are not expected to be present at bootstrap time. When the checkpoint is
    missing the adapter stays usable in ``dry_run`` mode, which returns an
    empty detection set so the rest of the pipeline can still be exercised.
    """

    def __init__(self, cfg: DetectorSection, weights_root: Path | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        self.weights_root = Path(weights_root) if weights_root else None
        self._model: nn.Module | None = None
        self._dry_run: bool = True

    @property
    def dry_run(self) -> bool:
        return self._dry_run

    def resolve_checkpoint(self) -> Path | None:
        if self.weights_root is None:
            return None
        candidate = self.weights_root / self.cfg.checkpoint
        return candidate if candidate.exists() else None

    def load(self) -> None:
        ckpt = self.resolve_checkpoint()
        if ckpt is None:
            self._dry_run = True
            return
        try:
            from ultralytics import YOLO  # type: ignore
        except ModuleNotFoundError:
            self._dry_run = True
            return
        self._model = YOLO(str(ckpt))
        self._dry_run = False

    @torch.no_grad()
    def detect(self, frame: np.ndarray, modality: str) -> list[Detection]:
        if self._dry_run or self._model is None:
            return []
        results = self._model.predict(
            source=frame,
            imgsz=self.cfg.imgsz,
            conf=0.3,
            verbose=False,
        )
        detections: list[Detection] = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
            conf = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
            cls = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)
            for coord, score, class_id in zip(xyxy, conf, cls):
                detections.append(
                    Detection(
                        xyxy=(float(coord[0]), float(coord[1]), float(coord[2]), float(coord[3])),
                        score=float(score),
                        class_id=int(class_id),
                        modality=modality,
                    )
                )
        return detections

    def detect_pair(self, rgb_frame: np.ndarray, ir_frame: np.ndarray) -> DetectorOutput:
        return DetectorOutput(
            rgb=self.detect(rgb_frame, modality="rgb"),
            ir=self.detect(ir_frame, modality="ir"),
        )
