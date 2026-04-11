"""MM-UAV tri-modal dataset loader for BORZOI.

The upstream benchmark stores each sequence as a tuple of aligned frame
directories ``rgb_frame`` / ``ir_frame`` / ``event_frame`` with ground truth
in ``gt_rgb/gt.txt`` and ``gt_ir/gt.txt``. This loader materializes frames on
demand so the scaffold can be exercised against a small local slice without
pulling the full ~400 GB Baidu release.

Paper reference: §III (dataset) and §V.A (training recipe).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except ImportError:  # pragma: no cover - exercised only in minimal envs
    cv2 = None  # type: ignore

from .data import enumerate_mm_uav_sequences
from .types import SequencePaths


@dataclass(slots=True)
class TriModalFrame:
    sequence: str
    frame_index: int
    rgb: np.ndarray
    ir: np.ndarray
    event: np.ndarray | None


@dataclass(slots=True)
class GroundTruthRow:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float
    conf: float = 1.0


def _sorted_frames(directory: Path, extensions: tuple[str, ...]) -> list[Path]:
    frames: set[Path] = set()
    for ext in extensions:
        frames.update(directory.glob(f"*{ext}"))

    def _key(path: Path) -> tuple[int, str]:
        stem = path.stem
        try:
            return (0, f"{int(stem):020d}")
        except ValueError:
            return (1, stem)

    return sorted(frames, key=_key)


def _read_image(path: Path) -> np.ndarray:
    if cv2 is None:
        raise RuntimeError("opencv-python-headless is required to load frames")
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not decode {path}")
    return img


def parse_gt_file(path: Path) -> list[GroundTruthRow]:
    rows: list[GroundTruthRow] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 6:
                continue
            frame = int(float(parts[0]))
            track_id = int(float(parts[1]))
            x, y, w, h = (float(parts[i]) for i in (2, 3, 4, 5))
            conf = float(parts[6]) if len(parts) > 6 else 1.0
            rows.append(GroundTruthRow(frame=frame, track_id=track_id, x=x, y=y, w=w, h=h, conf=conf))
    return rows


class MMUAVSequenceDataset:
    """Iterable-style loader for a single MM-UAV sequence."""

    IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

    def __init__(self, sequence: SequencePaths) -> None:
        self.sequence = sequence
        self.rgb_frames = _sorted_frames(sequence.rgb_dir, self.IMAGE_EXTS)
        self.ir_frames = _sorted_frames(sequence.ir_dir, self.IMAGE_EXTS)
        self.event_frames = (
            _sorted_frames(sequence.event_dir, self.IMAGE_EXTS) if sequence.event_dir is not None else []
        )
        self.length = min(len(self.rgb_frames), len(self.ir_frames))
        self.gt_rgb = parse_gt_file(sequence.gt_rgb) if sequence.gt_rgb is not None else []
        self.gt_ir = parse_gt_file(sequence.gt_ir) if sequence.gt_ir is not None else []

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> TriModalFrame:
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rgb = _read_image(self.rgb_frames[index])
        ir = _read_image(self.ir_frames[index])
        event = _read_image(self.event_frames[index]) if index < len(self.event_frames) else None
        return TriModalFrame(
            sequence=self.sequence.root.name,
            frame_index=index,
            rgb=rgb,
            ir=ir,
            event=event,
        )


def build_sequence_datasets(root: str | Path) -> list[MMUAVSequenceDataset]:
    return [MMUAVSequenceDataset(seq) for seq in enumerate_mm_uav_sequences(root)]
