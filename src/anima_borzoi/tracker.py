"""Event-assisted association formulas for the BORZOI bootstrap."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import EventMotionEmbedding


def compute_event_motion_embedding(event_crop: np.ndarray) -> EventMotionEmbedding:
    mask = event_crop > 0
    points = np.argwhere(mask)
    if points.size == 0:
        return EventMotionEmbedding(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    ys = points[:, 0].astype(np.float32)
    xs = points[:, 1].astype(np.float32)
    height, width = event_crop.shape[:2]
    return EventMotionEmbedding(
        non_background_pixels=float(points.shape[0]),
        mean_x=float(xs.mean() / max(width, 1)),
        std_x=float(xs.std() / max(width, 1)),
        mean_y=float(ys.mean() / max(height, 1)),
        std_y=float(ys.std() / max(height, 1)),
        range_x=float((xs.max() - xs.min()) / max(width, 1)),
        range_y=float((ys.max() - ys.min()) / max(height, 1)),
    )


def cosine_distance(left: np.ndarray, right: np.ndarray) -> float:
    left_norm = np.linalg.norm(left)
    right_norm = np.linalg.norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 1.0
    return 1.0 - float(np.dot(left, right) / (left_norm * right_norm))


def stage_one_distance(iou_distance: float, appearance_distance: float) -> float:
    return min(iou_distance, appearance_distance)


def stage_three_distance(
    iou_distance: float,
    appearance_distance: float,
    motion_distance: float,
    iou_threshold: float,
    motion_threshold: float,
) -> float:
    filtered_motion = motion_distance if motion_distance <= motion_threshold else 1.0
    if iou_distance > iou_threshold:
        return 1.0
    return max(appearance_distance, filtered_motion)


@dataclass(slots=True)
class AssociationResult:
    matches: list[tuple[int, int]]
    unmatched_rows: list[int]
    unmatched_cols: list[int]


def hungarian_assign(cost_matrix: np.ndarray, max_cost: float = 1.0) -> AssociationResult:
    if cost_matrix.size == 0:
        return AssociationResult(matches=[], unmatched_rows=[], unmatched_cols=[])
    rows, cols = linear_sum_assignment(cost_matrix)
    matches: list[tuple[int, int]] = []
    matched_rows: set[int] = set()
    matched_cols: set[int] = set()
    for row, col in zip(rows, cols):
        if cost_matrix[row, col] <= max_cost:
            matches.append((int(row), int(col)))
            matched_rows.add(int(row))
            matched_cols.add(int(col))
    unmatched_rows = [idx for idx in range(cost_matrix.shape[0]) if idx not in matched_rows]
    unmatched_cols = [idx for idx in range(cost_matrix.shape[1]) if idx not in matched_cols]
    return AssociationResult(matches=matches, unmatched_rows=unmatched_rows, unmatched_cols=unmatched_cols)
