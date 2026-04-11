from pathlib import Path

import numpy as np
import pytest

try:
    import cv2
except ImportError:
    cv2 = None

from anima_borzoi.config import load_config
from anima_borzoi.data import enumerate_mm_uav_sequences
from anima_borzoi.dataset import MMUAVSequenceDataset
from anima_borzoi.inference import InferenceRuntime
from anima_borzoi.streaming import StreamPredictor


def _write(path: Path) -> None:
    assert cv2 is not None
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), (np.random.rand(16, 16, 3) * 255).astype(np.uint8))


@pytest.mark.skipif(cv2 is None, reason="opencv required")
def test_stream_predictor_yields_one_output_per_frame(tmp_path):
    seq = tmp_path / "train" / "seq001"
    for frame in ("0001.jpg", "0002.jpg"):
        _write(seq / "rgb_frame" / frame)
        _write(seq / "ir_frame" / frame)
        _write(seq / "event_frame" / frame)

    sequences = enumerate_mm_uav_sequences(tmp_path)
    dataset = MMUAVSequenceDataset(sequences[0])
    runtime = InferenceRuntime.build(load_config(), weights_root=None)
    predictor = StreamPredictor(runtime=runtime)

    results = predictor.predict_list(dataset)
    assert len(results) == 2
    assert [r.frame_index for r in results] == [0, 1]
