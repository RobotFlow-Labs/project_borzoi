import numpy as np

from anima_borzoi.tracker import compute_event_motion_embedding, stage_three_distance


def test_event_motion_embedding_counts_non_background_pixels():
    crop = np.zeros((8, 8), dtype=np.uint8)
    crop[2:4, 3:5] = 255
    embedding = compute_event_motion_embedding(crop)
    assert embedding.non_background_pixels == 4.0
    assert embedding.range_x > 0.0
    assert embedding.range_y > 0.0


def test_stage_three_distance_respects_iou_gate():
    score = stage_three_distance(0.95, 0.1, 0.1, iou_threshold=0.9, motion_threshold=0.2)
    assert score == 1.0
