"""Face detection + cropping.

Backends:
  1. MediaPipe Face Detector (Tasks API) - fast and accurate for close/medium faces
  2. OpenCV Haar cascade - ships with OpenCV; used when MediaPipe is unavailable
     or finds nothing (e.g. small, distant faces)

All images in this package are **RGB uint8 numpy arrays** of shape (H, W, 3).
"""
from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


MP_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite")
MP_MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "blaze_face_short_range.tflite"


def _mediapipe_model() -> str:
    """Download MediaPipe's face detector model (~230 KB) on first use."""
    if not MP_MODEL_PATH.exists():
        MP_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
    return str(MP_MODEL_PATH)


@dataclass
class Face:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) of the (margin-expanded) crop, in pixels
    crop: np.ndarray                 # RGB face crop
    score: float                     # detector confidence (1.0 for Haar, which has no score)


def expand_box(x: float, y: float, w: float, h: float, img_w: int, img_h: int,
               margin: float = 0.25) -> tuple[int, int, int, int]:
    """Turn a tight face box into a square box with extra margin, clipped to the image.

    Deepfake classifiers are usually trained on face crops that include some forehead,
    chin and background - blending artifacts often live at the face boundary.
    """
    cx, cy = x + w / 2, y + h / 2
    side = max(w, h) * (1 + margin)
    x1 = int(round(max(0, cx - side / 2)))
    y1 = int(round(max(0, cy - side / 2)))
    x2 = int(round(min(img_w, cx + side / 2)))
    y2 = int(round(min(img_h, cy + side / 2)))
    return x1, y1, x2, y2


class FaceDetector:
    def __init__(self, backend: str = "auto", min_confidence: float = 0.5,
                 margin: float = 0.25, min_size: int = 40):
        self.min_confidence = min_confidence
        self.margin = margin
        self.min_size = min_size
        self._mp = None
        self._haar = None

        if backend in ("auto", "mediapipe"):
            try:
                import mediapipe as mp
                from mediapipe.tasks.python import BaseOptions, vision
                opts = vision.FaceDetectorOptions(base_options=BaseOptions(model_asset_path=_mediapipe_model()),
                                                  min_detection_confidence=min_confidence)
                self._mp = vision.FaceDetector.create_from_options(opts)
                self._mp_image = lambda rgb: mp.Image(image_format=mp.ImageFormat.SRGB,
                                                      data=np.ascontiguousarray(rgb))
                self.backend = "mediapipe"
            except Exception as exc:  # not installed / API changed / unsupported Python
                if backend == "mediapipe":
                    raise RuntimeError(f"MediaPipe unavailable: {exc}") from exc
        # Haar is always loaded: it is the main detector without MediaPipe, and a backup for
        # small/distant faces that MediaPipe's short-range model misses.
        self._haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self._haar.empty():
            raise RuntimeError("Could not load OpenCV Haar cascade")
        if self._mp is None:
            self.backend = "opencv-haar"

    # ------------------------------------------------------------------ detection
    def _raw_boxes(self, rgb: np.ndarray) -> list[tuple[float, float, float, float, float]]:
        """Return tight boxes as (x, y, w, h, score) in pixels."""
        if self._mp is not None:
            res = self._mp.detect(self._mp_image(rgb))
            if res.detections:
                return [(d.bounding_box.origin_x, d.bounding_box.origin_y, d.bounding_box.width,
                         d.bounding_box.height, float(d.categories[0].score)) for d in res.detections]
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        gray = cv2.equalizeHist(gray)
        boxes = self._haar.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                            minSize=(self.min_size, self.min_size))
        return [(float(x), float(y), float(bw), float(bh), 1.0) for (x, y, bw, bh) in boxes]

    def detect(self, rgb: np.ndarray, max_faces: int = 10) -> list[Face]:
        h, w = rgb.shape[:2]
        faces: list[Face] = []
        for x, y, bw, bh, score in self._raw_boxes(rgb):
            if bw < self.min_size or bh < self.min_size:
                continue
            x1, y1, x2, y2 = expand_box(x, y, bw, bh, w, h, self.margin)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            faces.append(Face((x1, y1, x2, y2), rgb[y1:y2, x1:x2].copy(), score))
        # biggest faces first - they are usually the subject
        faces.sort(key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
        return faces[:max_faces]


def load_image_rgb(path_or_bytes) -> np.ndarray:
    """Load an image from a path or raw bytes as RGB uint8."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        buf = np.frombuffer(path_or_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    else:
        bgr = cv2.imdecode(np.fromfile(str(path_or_bytes), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
