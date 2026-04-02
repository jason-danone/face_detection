from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from face_detection_benchmark.utils import LIGHT_GREEN, clip_bbox, normalize_face_crop

BBox = tuple[int, int, int, int]
DEFAULT_RAW_X_OFFSET = 600


@dataclass(slots=True, frozen=True)
class PanelRect:
    x: int
    y: int
    width: int
    height: int


@dataclass(slots=True, frozen=True)
class CompositeLayout:
    canvas_width: int = 1280
    canvas_height: int = 1280
    outer_margin: int = 24
    row_gap: int = 24
    column_gap: int = 24
    title_height: int = 36
    raw_panel: PanelRect = PanelRect(24, 24, 1232, 684)
    crop_panel: PanelRect = PanelRect(24, 732, 604, 524)
    face_panel: PanelRect = PanelRect(652, 732, 604, 524)
    background_color: tuple[int, int, int] = (0, 0, 0)
    border_color: tuple[int, int, int] = (48, 48, 48)
    label_color: tuple[int, int, int] = (255, 255, 255)
    bbox_color: tuple[int, int, int] = LIGHT_GREEN
    raw_x_offset: int = DEFAULT_RAW_X_OFFSET


DEFAULT_LAYOUT = CompositeLayout()


def map_crop_bbox_to_raw(
    crop_bbox: BBox | None,
    raw_frame_shape: tuple[int, int, int],
    x_offset: int = DEFAULT_RAW_X_OFFSET,
) -> BBox | None:
    if crop_bbox is None:
        return None
    x1, y1, x2, y2 = crop_bbox
    return clip_bbox((x1 + x_offset, y1, x2 + x_offset, y2), raw_frame_shape)


def compose_composite_frame(
    raw_frame: np.ndarray,
    crop_frame: np.ndarray,
    crop_bbox: BBox | None,
    raw_bbox: BBox | None,
    layout: CompositeLayout = DEFAULT_LAYOUT,
) -> np.ndarray:
    canvas = np.full(
        (layout.canvas_height, layout.canvas_width, 3),
        layout.background_color,
        dtype=np.uint8,
    )

    raw_overlay = _draw_bbox(raw_frame, raw_bbox, color=layout.bbox_color)
    crop_overlay = _draw_bbox(crop_frame, crop_bbox, color=layout.bbox_color)
    face_crop = normalize_face_crop(crop_frame, crop_bbox, output_size=72)

    _render_panel(canvas, layout.raw_panel, "Raw", raw_overlay, layout)
    _render_panel(canvas, layout.crop_panel, "Crop", crop_overlay, layout)
    _render_panel(canvas, layout.face_panel, "Face Detected", face_crop, layout)
    return canvas


def _draw_bbox(
    frame: np.ndarray,
    bbox: BBox | None,
    color: tuple[int, int, int],
) -> np.ndarray:
    overlay = frame.copy()
    if bbox is None:
        return overlay
    x1, y1, x2, y2 = clip_bbox(bbox, overlay.shape)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
    return overlay


def _render_panel(
    canvas: np.ndarray,
    panel: PanelRect,
    label: str,
    frame: np.ndarray,
    layout: CompositeLayout,
) -> None:
    x1 = panel.x
    y1 = panel.y
    x2 = panel.x + panel.width
    y2 = panel.y + panel.height
    cv2.rectangle(canvas, (x1, y1), (x2, y2), layout.border_color, 1)
    cv2.putText(
        canvas,
        label,
        (x1 + 12, y1 + 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        layout.label_color,
        2,
        cv2.LINE_AA,
    )
    cv2.line(
        canvas,
        (x1, y1 + layout.title_height),
        (x2, y1 + layout.title_height),
        layout.border_color,
        1,
    )

    content_width = panel.width
    content_height = panel.height - layout.title_height
    resized = _resize_to_fit(frame, content_width, content_height)
    resized_height, resized_width = resized.shape[:2]
    content_x = x1 + (content_width - resized_width) // 2
    content_y = y1 + layout.title_height + (content_height - resized_height) // 2
    canvas[content_y : content_y + resized_height, content_x : content_x + resized_width] = resized


def _resize_to_fit(frame: np.ndarray, max_width: int, max_height: int) -> np.ndarray:
    height, width = frame.shape[:2]
    scale = min(max_width / width, max_height / height)
    target_width = max(1, int(round(width * scale)))
    target_height = max(1, int(round(height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame, (target_width, target_height), interpolation=interpolation)
