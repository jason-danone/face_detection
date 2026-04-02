# Face Detection Benchmark

This project compares three face pipelines on `data/example/003-large.mp4`:

- MediaPipe FaceDetector with `models/blaze_face_short_range.tflite`
- MediaPipe FaceLandmarker with `models/face_landmarker.task`
- RetinaFace with `models/mobilenet0.25_Final.pth`

The main deliverable is a notebook at `notebooks/face_detector_comparison.ipynb` that precomputes detections, then lets you inspect every frame side by side:

- the full frame with a light-green bounding box and method-native landmarks
- the normalized `72x72` face crop

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

## Launch

```bash
jupyter notebook notebooks/face_detector_comparison.ipynb
```

The notebook caches detector outputs under `outputs/example_detector_results.pkl` so repeated inspection does not rerun inference unless you delete the cache.

On this macOS environment, MediaPipe task creation may fail from a headless shell with an `NSOpenGLPixelFormat` error. If that happens, start the notebook from a regular GUI login session instead of a headless terminal.

## Tests

```bash
pytest
```

The included tests cover crop normalization, bbox clipping, miss handling, and primary-face selection logic.
