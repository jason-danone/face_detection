from __future__ import annotations

import pickle
from pathlib import Path

from .mediapipe_backends import MediaPipeFaceDetectorBackend, MediaPipeFaceLandmarkerBackend
from .retinaface_backend import RetinaFaceDetectorBackend
from .types import BenchmarkRun, DetectionResult
from .utils import make_detection_result, select_primary_candidate
from .video import VideoReader

DETECTOR_NAMES = ("mediapipe_face_detector", "mediapipe_face_landmarker", "retinaface")


def _timestamp_ms(frame_index: int, fps: float) -> int:
    if fps <= 0:
        return frame_index * 33
    return int(round(frame_index * 1000.0 / fps))


def _build_backend(detector_name: str, model_dir: str | Path):
    model_dir = Path(model_dir)
    if detector_name == "mediapipe_face_detector":
        return MediaPipeFaceDetectorBackend(model_dir / "blaze_face_short_range.tflite")
    if detector_name == "mediapipe_face_landmarker":
        return MediaPipeFaceLandmarkerBackend(model_dir / "face_landmarker.task")
    if detector_name == "retinaface":
        return RetinaFaceDetectorBackend(model_dir / "mobilenet0.25_Final.pth")
    raise ValueError(f"Unsupported detector: {detector_name}")


def run_detector_on_video(
    video_path: str | Path,
    detector_name: str,
    model_dir: str | Path,
) -> list[DetectionResult]:
    backend = _build_backend(detector_name, model_dir)
    previous_bbox: tuple[int, int, int, int] | None = None
    try:
        with VideoReader(video_path) as reader:
            results: list[DetectionResult] = []
            for frame_index, frame in reader.iter_frames():
                candidates = backend.detect(frame, _timestamp_ms(frame_index, reader.metadata.fps))
                candidate = select_primary_candidate(candidates, previous_bbox=previous_bbox)
                result = make_detection_result(frame_index, detector_name, candidate)
                if result.bbox_xyxy is not None:
                    previous_bbox = result.bbox_xyxy
                results.append(result)
            return results
    finally:
        close = getattr(backend, "close", None)
        if callable(close):
            close()


def run_all_detectors(video_path: str | Path, model_dir: str | Path) -> BenchmarkRun:
    with VideoReader(video_path) as reader:
        metadata = reader.metadata

    results_by_detector = {
        detector_name: run_detector_on_video(video_path, detector_name, model_dir)
        for detector_name in DETECTOR_NAMES
    }
    return BenchmarkRun(
        video_path=str(video_path),
        metadata=metadata,
        results_by_detector=results_by_detector,
    )


def load_or_run_benchmark(
    video_path: str | Path,
    model_dir: str | Path,
    cache_path: str | Path,
) -> BenchmarkRun:
    cache_path = Path(cache_path)
    if cache_path.exists():
        with cache_path.open("rb") as handle:
            return pickle.load(handle)

    benchmark = run_all_detectors(video_path, model_dir)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as handle:
        pickle.dump(benchmark, handle)
    return benchmark
