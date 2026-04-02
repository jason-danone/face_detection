from __future__ import annotations

from pathlib import Path

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from face_detection_benchmark.utils import DetectionCandidate, clip_bbox


class MediaPipeFaceDetectorBackend:
    def __init__(self, model_path: str | Path) -> None:
        options = vision.FaceDetectorOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=0.3,
        )
        self._detector = vision.FaceDetector.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[DetectionCandidate]:
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        frame_rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        result = self._detector.detect_for_video(frame_rgb, timestamp_ms)
        candidates: list[DetectionCandidate] = []
        for detection in result.detections:
            bbox = detection.bounding_box
            candidate_bbox = clip_bbox(
                (
                    bbox.origin_x,
                    bbox.origin_y,
                    bbox.origin_x + bbox.width,
                    bbox.origin_y + bbox.height,
                ),
                frame_bgr.shape,
            )
            score = float(detection.categories[0].score) if detection.categories else 0.0
            candidates.append(DetectionCandidate(bbox_xyxy=candidate_bbox, confidence=score, landmarks=None))
        return candidates

    def close(self) -> None:
        self._detector.close()


class MediaPipeFaceLandmarkerBackend:
    def __init__(self, model_path: str | Path, num_faces: int = 5) -> None:
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(
                model_asset_path=str(model_path),
                delegate=python.BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[DetectionCandidate]:
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        frame_rgb = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=frame_rgb,
        )
        result = self._landmarker.detect_for_video(frame_rgb, timestamp_ms)
        height, width = frame_bgr.shape[:2]
        candidates: list[DetectionCandidate] = []

        for face_landmarks in result.face_landmarks:
            xs = np.array([landmark.x * width for landmark in face_landmarks], dtype=np.float32)
            ys = np.array([landmark.y * height for landmark in face_landmarks], dtype=np.float32)
            candidate_bbox = clip_bbox((xs.min(), ys.min(), xs.max(), ys.max()), frame_bgr.shape)
            landmarks = np.stack((xs, ys), axis=1)
            candidates.append(DetectionCandidate(bbox_xyxy=candidate_bbox, confidence=1.0, landmarks=landmarks))
        return candidates

    def close(self) -> None:
        self._landmarker.close()
