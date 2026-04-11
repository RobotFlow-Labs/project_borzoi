import json

import numpy as np

from anima_borzoi.ros2_node import BorzoiNodeAdapter


def test_adapter_step_returns_json_payload():
    adapter = BorzoiNodeAdapter()
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    ir = np.zeros((32, 32), dtype=np.uint8)
    payload = adapter.step(rgb, ir, None)
    body = json.loads(payload)
    assert body["frame_index"] == 0
    assert "rgb_detections" in body
    assert "ir_detections" in body
    assert "tracks" in body


def test_adapter_reset_zeros_frame_counter():
    adapter = BorzoiNodeAdapter()
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    ir = np.zeros((16, 16), dtype=np.uint8)
    adapter.step(rgb, ir, None)
    adapter.step(rgb, ir, None)
    adapter.reset()
    payload = json.loads(adapter.step(rgb, ir, None))
    assert payload["frame_index"] == 0
