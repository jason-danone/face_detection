from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .types import VideoMetadata


class VideoReader:
    def __init__(self, video_path: str | Path) -> None:
        self.video_path = str(video_path)
        self._capture = cv2.VideoCapture(self.video_path)
        if not self._capture.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.video_path}")

        self.metadata = VideoMetadata(
            fps=float(self._capture.get(cv2.CAP_PROP_FPS) or 0.0),
            frame_count=int(self._capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            width=int(self._capture.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
            height=int(self._capture.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
        )

    def iter_frames(self) -> tuple[int, np.ndarray]:
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame_index = 0
        while True:
            ok, frame = self._capture.read()
            if not ok:
                break
            yield frame_index, frame
            frame_index += 1

    def get_frame(self, frame_index: int) -> np.ndarray:
        self._capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self._capture.read()
        if not ok:
            raise IndexError(f"Could not read frame {frame_index}")
        return frame

    def release(self) -> None:
        self._capture.release()

    def __enter__(self) -> "VideoReader":
        return self

    def __exit__(self, *_args: object) -> None:
        self.release()
