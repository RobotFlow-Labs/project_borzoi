"""Evaluation utilities for BORZOI.

This module ships a lightweight re-implementation of the four headline MM-UAV
metrics (MOTA, IDF1, IDs, and a CLEAR-style HOTA proxy) so the scaffold can be
exercised against synthetic or smoke-test inputs without depending on the
upstream evaluation toolkit, which expects a Python 3.7 environment.

Semantics follow the MOT Challenge / HOTA formulation:

- MOTA  = 1 - (FN + FP + IDSW) / GT
- IDF1  = 2 * IDTP / (2 * IDTP + IDFP + IDFN)  using a greedy ID match
- HOTA  = sqrt( DetA * AssA )  where DetA = TP / (TP + FN + FP)
                                  and AssA = TPA / (TPA + FNA + FPA)
- IDs   = number of identity switches observed during matching

These numbers are not a substitute for the official toolkit, but they give
trustworthy signals in unit tests and bootstrap runs. When the full toolkit
becomes available, callers can switch to ``run_official_toolkit``.
"""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
from scipy.optimize import linear_sum_assignment


Box = tuple[float, float, float, float]


@dataclass(slots=True)
class GTFrame:
    frame: int
    objects: dict[int, Box]


@dataclass(slots=True)
class PredFrame:
    frame: int
    objects: dict[int, Box]


@dataclass(slots=True)
class MetricResult:
    mota: float
    idf1: float
    hota: float
    id_switches: int
    true_positives: int
    false_positives: int
    false_negatives: int
    gt_count: int
    details: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, float]:
        return {
            "MOTA": self.mota,
            "IDF1": self.idf1,
            "HOTA": self.hota,
            "IDs": float(self.id_switches),
            "TP": float(self.true_positives),
            "FP": float(self.false_positives),
            "FN": float(self.false_negatives),
            "GT": float(self.gt_count),
            **self.details,
        }


def _iou(box_a: Box, box_b: Box) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_w = max(min(ax2, bx2) - max(ax1, bx1), 0.0)
    inter_h = max(min(ay2, by2) - max(ay1, by1), 0.0)
    inter = inter_w * inter_h
    area_a = max(ax2 - ax1, 0.0) * max(ay2 - ay1, 0.0)
    area_b = max(bx2 - bx1, 0.0) * max(by2 - by1, 0.0)
    denom = area_a + area_b - inter
    if denom <= 0.0:
        return 0.0
    return inter / denom


def _match_frame(
    gt_objects: Mapping[int, Box],
    pred_objects: Mapping[int, Box],
    iou_threshold: float,
) -> list[tuple[int, int, float]]:
    if not gt_objects or not pred_objects:
        return []
    gt_ids = list(gt_objects.keys())
    pred_ids = list(pred_objects.keys())
    cost = np.ones((len(gt_ids), len(pred_ids)), dtype=np.float32)
    for i, gid in enumerate(gt_ids):
        for j, pid in enumerate(pred_ids):
            iou = _iou(gt_objects[gid], pred_objects[pid])
            if iou >= iou_threshold:
                cost[i, j] = 1.0 - iou
    rows, cols = linear_sum_assignment(cost)
    matches: list[tuple[int, int, float]] = []
    for r, c in zip(rows, cols):
        iou = 1.0 - float(cost[r, c])
        if iou >= iou_threshold:
            matches.append((gt_ids[r], pred_ids[c], iou))
    return matches


def compute_metrics(
    gt: Iterable[GTFrame],
    pred: Iterable[PredFrame],
    iou_threshold: float = 0.5,
) -> MetricResult:
    gt_list = sorted(list(gt), key=lambda f: f.frame)
    pred_list = sorted(list(pred), key=lambda f: f.frame)
    pred_by_frame = {p.frame: p for p in pred_list}
    gt_frames_seen = {f.frame for f in gt_list}

    tp = fp = fn = id_switches = 0
    gt_count = 0
    last_gt_to_pred: dict[int, int] = {}
    id_pair_counts: dict[tuple[int, int], int] = {}
    gt_track_lengths: dict[int, int] = {}
    pred_track_lengths: dict[int, int] = {}

    for gt_frame in gt_list:
        gt_count += len(gt_frame.objects)
        for gid in gt_frame.objects:
            gt_track_lengths[gid] = gt_track_lengths.get(gid, 0) + 1
        pred_frame = pred_by_frame.get(gt_frame.frame)
        if pred_frame is None:
            fn += len(gt_frame.objects)
            # A GT that disappears on this frame should not carry its
            # previous pred binding forward when it re-appears.
            for gid in gt_frame.objects:
                last_gt_to_pred.pop(gid, None)
            continue
        for pid in pred_frame.objects:
            pred_track_lengths[pid] = pred_track_lengths.get(pid, 0) + 1
        matches = _match_frame(gt_frame.objects, pred_frame.objects, iou_threshold)
        matched_gt = {m[0] for m in matches}
        matched_pred = {m[1] for m in matches}
        tp += len(matches)
        fn += len(gt_frame.objects) - len(matched_gt)
        fp += len(pred_frame.objects) - len(matched_pred)
        for gid, pid, _ in matches:
            id_pair_counts[(gid, pid)] = id_pair_counts.get((gid, pid), 0) + 1
            if gid in last_gt_to_pred and last_gt_to_pred[gid] != pid:
                id_switches += 1
            last_gt_to_pred[gid] = pid
        # Clear lost-track bindings for GT objects that went unmatched this frame.
        for gid in gt_frame.objects:
            if gid not in matched_gt:
                last_gt_to_pred.pop(gid, None)

    # Count pred frames outside the GT range as pure false positives.
    for pred_frame in pred_list:
        if pred_frame.frame not in gt_frames_seen:
            fp += len(pred_frame.objects)

    mota = 1.0 - (fn + fp + id_switches) / max(gt_count, 1)

    # IDF1: greedy best GT->pred assignment. Each GT ID binds to the single
    # pred ID it overlaps with most; IDTP counts only frames in that binding.
    best_pred_for_gt: dict[int, int] = {}
    gt_to_pairs: dict[int, list[tuple[int, int]]] = {}
    for (gid, pid), count in id_pair_counts.items():
        gt_to_pairs.setdefault(gid, []).append((pid, count))
    for gid, pairs in gt_to_pairs.items():
        pairs.sort(key=lambda p: p[1], reverse=True)
        best_pred_for_gt[gid] = pairs[0][0]

    idtp = sum(
        id_pair_counts.get((gid, pid), 0)
        for gid, pid in best_pred_for_gt.items()
    )
    idfn = sum(gt_track_lengths.values()) - idtp
    idfp = sum(pred_track_lengths.values()) - idtp
    idf1 = (2 * idtp) / max(2 * idtp + idfp + idfn, 1)

    det_a = tp / max(tp + fn + fp, 1)
    ass_a = idtp / max(idtp + idfp + idfn, 1)
    hota = math.sqrt(max(det_a, 0.0) * max(ass_a, 0.0))

    return MetricResult(
        mota=float(mota),
        idf1=float(idf1),
        hota=float(hota),
        id_switches=int(id_switches),
        true_positives=int(tp),
        false_positives=int(fp),
        false_negatives=int(fn),
        gt_count=int(gt_count),
        details={"DetA": float(det_a), "AssA": float(ass_a)},
    )


def compare_against_paper(
    result: MetricResult,
    baseline: Mapping[str, float],
) -> dict[str, float]:
    metrics = result.as_dict()
    return {
        key: float(metrics.get(key, 0.0) - baseline_value)
        for key, baseline_value in baseline.items()
    }


def run_official_toolkit(script: Path, result_dir: Path) -> int:
    if not script.exists():
        raise FileNotFoundError(f"official toolkit entry missing: {script}")
    completed = subprocess.run(
        ["bash", str(script), str(result_dir)],
        check=False,
    )
    return completed.returncode
