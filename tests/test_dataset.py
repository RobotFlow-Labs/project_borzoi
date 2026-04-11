from pathlib import Path

import numpy as np

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

import pytest

from anima_borzoi.data import enumerate_mm_uav_sequences
from anima_borzoi.dataset import MMUAVSequenceDataset, parse_gt_file


def _write_image(path: Path, shape: tuple[int, int, int]) -> None:
    assert cv2 is not None
    img = (np.random.rand(*shape) * 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


@pytest.mark.skipif(cv2 is None, reason="opencv required")
def test_tri_modal_sequence_loads_synthetic_frames(tmp_path):
    seq_dir = tmp_path / "train" / "seq001"
    _write_image(seq_dir / "rgb_frame" / "0001.jpg", (16, 16, 3))
    _write_image(seq_dir / "ir_frame" / "0001.jpg", (16, 16, 3))
    _write_image(seq_dir / "event_frame" / "0001.jpg", (16, 16, 3))

    sequences = enumerate_mm_uav_sequences(tmp_path)
    assert len(sequences) == 1

    dataset = MMUAVSequenceDataset(sequences[0])
    assert len(dataset) == 1
    frame = dataset[0]
    assert frame.sequence == "seq001"
    assert frame.rgb.shape[:2] == (16, 16)
    assert frame.ir.shape[:2] == (16, 16)


def test_parse_gt_file_accepts_comma_and_space(tmp_path):
    path = tmp_path / "gt.txt"
    path.write_text("1,2,10.0,20.0,30.0,40.0,0.9\n2 2 11 21 30 40\n")
    rows = parse_gt_file(path)
    assert len(rows) == 2
    assert rows[0].track_id == 2
    assert rows[0].conf == 0.9
    assert rows[1].conf == 1.0
