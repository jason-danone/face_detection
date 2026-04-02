from __future__ import annotations

from pathlib import Path

import cv2

from face_detection_benchmark.pipeline import load_or_run_benchmark
from face_detection_benchmark.utils import clip_bbox
from face_detection_benchmark.video import VideoReader
from .matching import MatchedVideoPair
from .rendering import compose_composite_frame, map_crop_bbox_to_raw
from .rendering import CompositeLayout, DEFAULT_LAYOUT
from .tracking import smooth_detection_track


def export_composite_video(
    pair: MatchedVideoPair,
    model_dir: str | Path,
    output_path: str | Path,
    cache_path: str | Path | None = None,
    detector_name: str = "retinaface",
    window_size: int = 9,
    max_gap: int = 5,
    layout: CompositeLayout = DEFAULT_LAYOUT,
) -> Path:
    output_path = Path(output_path)
    if cache_path is None:
        cache_path = output_path.parent / "cache" / f"{pair.prefix}-{detector_name}.pkl"
    cache_path = Path(cache_path)

    benchmark = load_or_run_benchmark(pair.crop_video_path, model_dir, cache_path)
    if detector_name not in benchmark.results_by_detector:
        raise ValueError(f"Unsupported detector for export: {detector_name}")

    smoothed_track = smooth_detection_track(
        benchmark.results_by_detector[detector_name],
        window_size=window_size,
        max_gap=max_gap,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (layout.canvas_width, layout.canvas_height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video for writing: {output_path}")

    try:
        with VideoReader(pair.raw_video_path) as raw_reader, VideoReader(pair.crop_video_path) as crop_reader:
            for (raw_index, raw_frame), (crop_index, crop_frame) in zip(
                raw_reader.iter_frames(),
                crop_reader.iter_frames(),
            ):
                frame_index = min(raw_index, crop_index)
                if frame_index >= len(smoothed_track):
                    break

                crop_bbox = smoothed_track[frame_index]
                if crop_bbox is not None:
                    crop_bbox = clip_bbox(crop_bbox, crop_frame.shape)
                raw_bbox = map_crop_bbox_to_raw(
                    crop_bbox,
                    raw_frame.shape,
                    x_offset=layout.raw_x_offset,
                )
                composite = compose_composite_frame(
                    raw_frame=raw_frame,
                    crop_frame=crop_frame,
                    crop_bbox=crop_bbox,
                    raw_bbox=raw_bbox,
                    layout=layout,
                )
                writer.write(composite)
    finally:
        writer.release()
    return output_path
