import numpy as np

from anima_borzoi.config import load_config
from anima_borzoi.inference import InferenceRuntime


def test_inference_runtime_steps_without_detections():
    config = load_config()
    runtime = InferenceRuntime.build(config, weights_root=None)

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    ir = np.zeros((32, 32), dtype=np.uint8)
    event = np.zeros((16, 16), dtype=np.uint8)

    output = runtime.step(frame_index=0, rgb=rgb, ir=ir, event=event)
    assert output.frame_index == 0
    assert output.detections.rgb == []
    assert output.detections.ir == []
    assert runtime.tracks == []


def test_inference_runtime_resets_clean():
    config = load_config()
    runtime = InferenceRuntime.build(config, weights_root=None)
    runtime.step(0, np.zeros((16, 16, 3), dtype=np.uint8), np.zeros((16, 16), dtype=np.uint8), None)
    runtime.reset()
    assert runtime.tracks == []
