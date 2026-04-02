import numpy as np

from face_detection_benchmark.utils import clip_bbox, make_miss_crop, normalize_face_crop


def test_clip_bbox_limits_coordinates_to_frame() -> None:
    frame = np.zeros((30, 40, 3), dtype=np.uint8)
    clipped = clip_bbox((-10, -5, 60, 45), frame.shape)
    assert clipped == (0, 0, 40, 30)


def test_normalize_face_crop_preserves_aspect_ratio_with_padding() -> None:
    frame = np.zeros((60, 100, 3), dtype=np.uint8)
    frame[10:50, 20:60] = 255
    crop = normalize_face_crop(frame, (20, 10, 60, 50), output_size=72)
    assert crop.shape == (72, 72, 3)
    assert crop[:, :, :].max() == 255


def test_normalize_face_crop_handles_tall_box_with_side_padding() -> None:
    frame = np.zeros((100, 60, 3), dtype=np.uint8)
    frame[10:90, 20:40] = 200
    crop = normalize_face_crop(frame, (20, 10, 40, 90), output_size=72)
    assert crop.shape == (72, 72, 3)
    assert np.all(crop[:, 0] == 0)
    assert np.all(crop[:, -1] == 0)


def test_make_miss_crop_returns_placeholder() -> None:
    crop = make_miss_crop()
    assert crop.shape == (72, 72, 3)
    assert crop.dtype == np.uint8
    assert crop.sum() > 0
