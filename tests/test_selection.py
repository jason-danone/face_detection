from face_detection_benchmark.utils import DetectionCandidate, select_primary_candidate


def test_select_primary_candidate_uses_highest_confidence_without_history() -> None:
    candidates = [
        DetectionCandidate((0, 0, 10, 10), 0.55, None),
        DetectionCandidate((20, 20, 40, 40), 0.91, None),
    ]
    selected = select_primary_candidate(candidates, previous_bbox=None)
    assert selected is not None
    assert selected.bbox_xyxy == (20, 20, 40, 40)


def test_select_primary_candidate_prefers_iou_when_scores_are_close() -> None:
    previous_bbox = (40, 40, 80, 80)
    candidates = [
        DetectionCandidate((5, 5, 25, 25), 0.93, None),
        DetectionCandidate((42, 42, 82, 82), 0.90, None),
    ]
    selected = select_primary_candidate(candidates, previous_bbox=previous_bbox, confidence_tolerance=0.05)
    assert selected is not None
    assert selected.bbox_xyxy == (42, 42, 82, 82)


def test_select_primary_candidate_returns_none_for_empty_list() -> None:
    assert select_primary_candidate([], previous_bbox=None) is None
