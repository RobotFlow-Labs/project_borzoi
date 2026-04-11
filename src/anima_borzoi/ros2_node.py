"""ROS2 node wrapper for BORZOI.

This module keeps all ROS2 imports lazy so the ANIMA package stays importable
on machines without ``rclpy`` installed (Mac MLX dev boxes, CI runners). The
node publishes detections and tracks on a stable schema so downstream ANIMA
consumers do not have to care which backend is doing the work.

Topics
------
- ``/borzoi/detections`` : ``anima_msgs/Detection2DArray``-ish JSON payload
- ``/borzoi/tracks``     : ``anima_msgs/Track2DArray``-ish JSON payload

Because the ANIMA custom message packages are not installed on every dev box,
this bootstrap publishes ``std_msgs/String`` with a JSON body. When the full
message packages land we swap in the real types without touching the
inference runtime or the config layer.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .config import BorzoiConfig, load_config
from .inference import FrameOutput, InferenceRuntime


def serialize_frame_output(output: FrameOutput) -> str:
    payload: dict[str, Any] = {
        "frame_index": output.frame_index,
        "rgb_detections": [asdict(det) for det in output.detections.rgb],
        "ir_detections": [asdict(det) for det in output.detections.ir],
        "tracks": [
            {
                "track_id": t.track_id,
                "last_box": list(t.last_box),
                "last_score": t.last_score,
                "hits": t.hits,
                "age": t.age,
            }
            for t in output.tracks
        ],
    }
    return json.dumps(payload)


class BorzoiNodeAdapter:
    """Backend-agnostic helper the ROS2 node uses for per-frame inference."""

    def __init__(self, config: BorzoiConfig | None = None, weights_root: Path | None = None) -> None:
        self.config = config or load_config()
        self.runtime = InferenceRuntime.build(self.config, weights_root=weights_root)
        self._frame_index = 0

    def step(self, rgb: np.ndarray, ir: np.ndarray, event: np.ndarray | None) -> str:
        output = self.runtime.step(self._frame_index, rgb, ir, event)
        self._frame_index += 1
        return serialize_frame_output(output)

    def reset(self) -> None:
        self.runtime.reset()
        self._frame_index = 0


def build_ros2_node():  # pragma: no cover - rclpy not available in CI
    """Return a live ROS2 node if rclpy is importable, else raise."""

    try:
        import rclpy  # type: ignore
        from rclpy.node import Node  # type: ignore
        from std_msgs.msg import String  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "rclpy is not installed. Install ros2-jazzy or run the node inside the anima-ros2 container."
        ) from exc

    class BorzoiNode(Node):
        def __init__(self) -> None:
            super().__init__("borzoi")
            self.adapter = BorzoiNodeAdapter()
            self.det_pub = self.create_publisher(String, "/borzoi/detections", 10)
            self.track_pub = self.create_publisher(String, "/borzoi/tracks", 10)

        def process_sample(self, rgb: np.ndarray, ir: np.ndarray, event: np.ndarray | None) -> None:
            payload = self.adapter.step(rgb, ir, event)
            msg = String()
            msg.data = payload
            self.det_pub.publish(msg)
            self.track_pub.publish(msg)

    rclpy.init()
    node = BorzoiNode()
    return rclpy, node
