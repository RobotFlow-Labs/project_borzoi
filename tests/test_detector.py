import numpy as np

from anima_borzoi.config import DetectorSection
from anima_borzoi.detector import Yolo26DetectorAdapter


def test_detector_starts_in_dry_run_when_weights_missing(tmp_path):
    cfg = DetectorSection(
        family="yolo26",
        variant="yolo26m",
        checkpoint="yolo26m.pt",
        imgsz=640,
        num_classes=1,
    )
    adapter = Yolo26DetectorAdapter(cfg, weights_root=tmp_path)
    adapter.load()
    assert adapter.dry_run is True
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    assert adapter.detect(frame, modality="rgb") == []
    pair = adapter.detect_pair(frame, frame)
    assert pair.rgb == [] and pair.ir == []


def test_resolve_checkpoint_returns_none_without_root():
    cfg = DetectorSection()
    adapter = Yolo26DetectorAdapter(cfg, weights_root=None)
    assert adapter.resolve_checkpoint() is None
