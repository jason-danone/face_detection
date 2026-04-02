from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .types import DetectionResult

LIGHT_GREEN = (144, 238, 144)


@dataclass(slots=True)
class DetectionCandidate:
    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    landmarks: np.ndarray | None = None


def clip_bbox(bbox_xyxy: tuple[int, int, int, int], frame_shape: tuple[int, int, int]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox_xyxy
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return x1, y1, x2, y2


def bbox_iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = first
    bx1, by1, bx2, by2 = second
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


def select_primary_candidate(
    candidates: list[DetectionCandidate],
    previous_bbox: tuple[int, int, int, int] | None,
    confidence_tolerance: float = 0.05,
) -> DetectionCandidate | None:
    if not candidates:
        return None

    ranked = sorted(candidates, key=lambda candidate: candidate.confidence, reverse=True)
    top_score = ranked[0].confidence
    close_candidates = [
        candidate for candidate in ranked if candidate.confidence >= top_score - confidence_tolerance
    ]
    if previous_bbox is None or len(close_candidates) == 1:
        return close_candidates[0]

    return max(
        close_candidates,
        key=lambda candidate: (bbox_iou(candidate.bbox_xyxy, previous_bbox), candidate.confidence),
    )


def make_detection_result(
    frame_index: int,
    detector_name: str,
    candidate: DetectionCandidate | None,
) -> DetectionResult:
    if candidate is None:
        return DetectionResult(
            frame_index=frame_index,
            bbox_xyxy=None,
            confidence=None,
            landmarks=None,
            detector_name=detector_name,
            is_miss=True,
        )
    return DetectionResult(
        frame_index=frame_index,
        bbox_xyxy=candidate.bbox_xyxy,
        confidence=candidate.confidence,
        landmarks=candidate.landmarks,
        detector_name=detector_name,
        is_miss=False,
    )


def make_miss_crop(output_size: int = 72, pad_value: int = 0) -> np.ndarray:
    crop = np.full((output_size, output_size, 3), pad_value, dtype=np.uint8)
    cv2.putText(
        crop,
        "MISS",
        (8, output_size // 2 + 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        LIGHT_GREEN,
        1,
        cv2.LINE_AA,
    )
    return crop


def normalize_face_crop(
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | None,
    output_size: int = 72,
    pad_value: int = 0,
) -> np.ndarray:
    if bbox is None:
        return make_miss_crop(output_size=output_size, pad_value=pad_value)

    x1, y1, x2, y2 = clip_bbox(bbox, frame.shape)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return make_miss_crop(output_size=output_size, pad_value=pad_value)

    crop_height, crop_width = crop.shape[:2]
    scale = min(output_size / crop_height, output_size / crop_width)
    resized_width = max(1, int(round(crop_width * scale)))
    resized_height = max(1, int(round(crop_height * scale)))
    resized = cv2.resize(crop, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    pad_top = (output_size - resized_height) // 2
    pad_bottom = output_size - resized_height - pad_top
    pad_left = (output_size - resized_width) // 2
    pad_right = output_size - resized_width - pad_left

    return cv2.copyMakeBorder(
        resized,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
        borderType=cv2.BORDER_CONSTANT,
        value=(pad_value, pad_value, pad_value),
    )


def render_detection_overlay(
    frame_bgr: np.ndarray,
    detection: DetectionResult,
    color: tuple[int, int, int] = LIGHT_GREEN,
) -> np.ndarray:
    overlay = frame_bgr.copy()
    if detection.bbox_xyxy is not None:
        x1, y1, x2, y2 = detection.bbox_xyxy
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

    if detection.landmarks is not None:
        for x, y in np.asarray(detection.landmarks, dtype=np.int32):
            cv2.circle(overlay, (int(x), int(y)), 1, color, -1)
    return overlay
