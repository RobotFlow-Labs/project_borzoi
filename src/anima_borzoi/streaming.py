"""Stream predictor for MM-UAV sequences.

Wraps ``InferenceRuntime`` with a per-sequence iterator that drives the
runtime over a ``MMUAVSequenceDataset`` and yields ``FrameOutput`` records.
The wrapper is the joint surface used by the evaluation pipeline and the
ROS2 adapter for loopback playback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from .dataset import MMUAVSequenceDataset
from .inference import FrameOutput, InferenceRuntime


@dataclass(slots=True)
class StreamPredictor:
    runtime: InferenceRuntime

    def predict(self, dataset: MMUAVSequenceDataset) -> Iterator[FrameOutput]:
        self.runtime.reset()
        for index in range(len(dataset)):
            frame = dataset[index]
            yield self.runtime.step(
                frame_index=index,
                rgb=frame.rgb,
                ir=frame.ir,
                event=frame.event,
            )

    def predict_list(self, dataset: MMUAVSequenceDataset) -> list[FrameOutput]:
        return list(self.predict(dataset))
