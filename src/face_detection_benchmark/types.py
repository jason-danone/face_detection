from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class DetectionResult:
    frame_index: int
    bbox_xyxy: tuple[int, int, int, int] | None
    confidence: float | None
    landmarks: np.ndarray | None
    detector_name: str
    is_miss: bool


@dataclass(slots=True)
class VideoMetadata:
    fps: float
    frame_count: int
    width: int
    height: int


@dataclass(slots=True)
class BenchmarkRun:
    video_path: str
    metadata: VideoMetadata
    results_by_detector: dict[str, list[DetectionResult]]
