from __future__ import annotations

import numpy as np

from face_detection_benchmark.types import DetectionResult


def smooth_detection_track(
    results: list[DetectionResult],
    window_size: int = 9,
    max_gap: int = 5,
) -> list[tuple[int, int, int, int] | None]:
    if window_size < 1 or window_size % 2 == 0:
        raise ValueError("window_size must be a positive odd integer")
    if max_gap < 0:
        raise ValueError("max_gap must be non-negative")
    if not results:
        return []

    components = np.full((len(results), 4), np.nan, dtype=np.float32)
    for index, result in enumerate(results):
        if result.bbox_xyxy is None:
            continue
        x1, y1, x2, y2 = result.bbox_xyxy
        width = max(1.0, float(x2 - x1))
        height = max(1.0, float(y2 - y1))
        components[index] = np.array(
            [(x1 + x2) / 2.0, (y1 + y2) / 2.0, width, height],
            dtype=np.float32,
        )

    interpolated = components.copy()
    for column in range(interpolated.shape[1]):
        interpolated[:, column] = _interpolate_short_gaps(interpolated[:, column], max_gap=max_gap)

    smoothed = interpolated.copy()
    for column in range(smoothed.shape[1]):
        smoothed[:, column] = _smooth_valid_spans(smoothed[:, column], window_size=window_size)

    bboxes: list[tuple[int, int, int, int] | None] = []
    for cx, cy, width, height in smoothed:
        if np.isnan([cx, cy, width, height]).any():
            bboxes.append(None)
            continue
        half_width = max(0.5, float(width) / 2.0)
        half_height = max(0.5, float(height) / 2.0)
        x1 = int(round(float(cx) - half_width))
        y1 = int(round(float(cy) - half_height))
        x2 = max(x1 + 1, int(round(float(cx) + half_width)))
        y2 = max(y1 + 1, int(round(float(cy) + half_height)))
        bboxes.append((x1, y1, x2, y2))
    return bboxes


def _interpolate_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    result = values.copy()
    valid_indices = np.flatnonzero(~np.isnan(result))
    if len(valid_indices) < 2 or max_gap == 0:
        return result

    for left, right in zip(valid_indices[:-1], valid_indices[1:]):
        gap = right - left - 1
        if gap <= 0 or gap > max_gap:
            continue
        result[left + 1 : right] = np.linspace(result[left], result[right], gap + 2, dtype=np.float32)[1:-1]
    return result


def _smooth_valid_spans(values: np.ndarray, window_size: int) -> np.ndarray:
    result = values.copy()
    valid_mask = ~np.isnan(result)
    if not valid_mask.any():
        return result

    valid_indices = np.flatnonzero(valid_mask)
    span_start = valid_indices[0]
    previous_index = valid_indices[0]
    for index in valid_indices[1:]:
        if index != previous_index + 1:
            _smooth_slice(result, span_start, previous_index + 1, window_size)
            span_start = index
        previous_index = index
    _smooth_slice(result, span_start, previous_index + 1, window_size)
    return result


def _smooth_slice(values: np.ndarray, start: int, stop: int, window_size: int) -> None:
    segment = values[start:stop].copy()
    if len(segment) == 0:
        return
    half_window = window_size // 2
    smoothed = segment.copy()
    for index in range(len(segment)):
        left = max(0, index - half_window)
        right = min(len(segment), index + half_window + 1)
        smoothed[index] = segment[left:right].mean(dtype=np.float32)
    values[start:stop] = smoothed
