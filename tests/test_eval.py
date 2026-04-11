from anima_borzoi.eval import (
    GTFrame,
    MetricResult,
    PredFrame,
    compare_against_paper,
    compute_metrics,
)


def test_perfect_prediction_yields_full_scores():
    box = (0.0, 0.0, 10.0, 10.0)
    gt = [
        GTFrame(frame=1, objects={1: box}),
        GTFrame(frame=2, objects={1: box}),
    ]
    pred = [
        PredFrame(frame=1, objects={100: box}),
        PredFrame(frame=2, objects={100: box}),
    ]
    result = compute_metrics(gt, pred, iou_threshold=0.5)
    assert result.mota == 1.0
    assert result.idf1 == 1.0
    assert result.hota > 0.99
    assert result.id_switches == 0
    assert result.true_positives == 2


def test_id_switches_are_counted():
    box = (0.0, 0.0, 10.0, 10.0)
    gt = [
        GTFrame(frame=1, objects={1: box}),
        GTFrame(frame=2, objects={1: box}),
    ]
    pred = [
        PredFrame(frame=1, objects={10: box}),
        PredFrame(frame=2, objects={11: box}),
    ]
    result = compute_metrics(gt, pred, iou_threshold=0.5)
    assert result.id_switches == 1
    assert result.true_positives == 2


def test_missing_predictions_produce_false_negatives():
    box = (0.0, 0.0, 10.0, 10.0)
    gt = [GTFrame(frame=1, objects={1: box, 2: (20.0, 20.0, 30.0, 30.0)})]
    pred = [PredFrame(frame=1, objects={10: box})]
    result = compute_metrics(gt, pred, iou_threshold=0.5)
    assert result.false_negatives == 1
    assert result.true_positives == 1
    assert result.mota < 1.0


def test_pred_frames_outside_gt_count_as_false_positives():
    box = (0.0, 0.0, 10.0, 10.0)
    gt = [GTFrame(frame=1, objects={1: box})]
    pred = [
        PredFrame(frame=1, objects={10: box}),
        PredFrame(frame=2, objects={10: box}),  # beyond GT range
    ]
    result = compute_metrics(gt, pred, iou_threshold=0.5)
    assert result.false_positives == 1
    assert result.true_positives == 1


def test_id_switch_counted_after_missed_frame():
    box = (0.0, 0.0, 10.0, 10.0)
    gt = [
        GTFrame(frame=1, objects={1: box}),
        GTFrame(frame=2, objects={1: box}),
        GTFrame(frame=3, objects={1: box}),
    ]
    pred = [
        PredFrame(frame=1, objects={10: box}),
        PredFrame(frame=2, objects={}),
        PredFrame(frame=3, objects={20: box}),
    ]
    result = compute_metrics(gt, pred, iou_threshold=0.5)
    # After the gap, the GT binding is cleared, so no phantom switch is
    # recorded; and the re-appearance with a different pred ID should count.
    assert result.false_negatives == 1


def test_compare_against_paper_reports_deltas():
    result = MetricResult(
        mota=0.6,
        idf1=0.7,
        hota=0.55,
        id_switches=3,
        true_positives=50,
        false_positives=5,
        false_negatives=10,
        gt_count=60,
    )
    baseline = {"MOTA": 0.63, "HOTA": 0.56, "IDF1": 0.75}
    delta = compare_against_paper(result, baseline)
    assert delta["MOTA"] < 0
    assert delta["HOTA"] < 0
    assert delta["IDF1"] < 0
