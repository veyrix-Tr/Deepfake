"""End-to-end pipeline: media -> faces -> P(fake) -> verdict.

Image:  detect faces -> classify every crop -> image score = max over faces
        (one manipulated face is enough to flag the image).
Video:  sample N frames evenly -> same as image per frame -> aggregate over time.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .faces import Face, FaceDetector
from .models import DeepfakeClassifier

AGGREGATIONS = ("mean", "median", "max", "top-25% mean")


# --------------------------------------------------------------------------- results
@dataclass
class FaceResult:
    bbox: tuple[int, int, int, int]
    crop: np.ndarray
    det_score: float
    p_fake: float


@dataclass
class ImageResult:
    faces: list[FaceResult]
    p_fake: float
    used_full_image: bool = False  # True when no face was found and we classified the whole image


@dataclass
class FrameResult:
    frame_idx: int
    t_sec: float
    frame: np.ndarray
    result: ImageResult


@dataclass
class VideoResult:
    frames: list[FrameResult]
    p_fake: float
    aggregation: str
    fps: float
    duration_sec: float
    frac_flagged: float               # share of analysed frames with p_fake >= threshold
    frames_without_faces: int = 0
    scores: list[float] = field(default_factory=list)


# --------------------------------------------------------------------------- helpers
def verdict(p_fake: float, threshold: float = 0.5, uncertain_band: float = 0.1) -> str:
    """Map a probability to REAL / UNCERTAIN / FAKE."""
    if p_fake >= threshold + uncertain_band:
        return "FAKE"
    if p_fake <= threshold - uncertain_band:
        return "REAL"
    return "UNCERTAIN"


def aggregate(scores, method: str = "mean") -> float:
    s = np.asarray(scores, dtype=np.float64)
    if s.size == 0:
        return float("nan")
    if method == "mean":
        return float(s.mean())
    if method == "median":
        return float(np.median(s))
    if method == "max":
        return float(s.max())
    if method == "top-25% mean":
        k = max(1, int(np.ceil(s.size * 0.25)))
        return float(np.sort(s)[-k:].mean())
    raise ValueError(f"Unknown aggregation {method!r}; choose from {AGGREGATIONS}")


def draw_faces(rgb: np.ndarray, faces: list[FaceResult], threshold: float = 0.5) -> np.ndarray:
    """Return a copy of the image with colour-coded boxes and P(fake) labels."""
    out = rgb.copy()
    thick = max(2, int(round(max(out.shape[:2]) / 300)))
    scale = max(0.5, max(out.shape[:2]) / 1000)
    for f in faces:
        x1, y1, x2, y2 = f.bbox
        fake = f.p_fake >= threshold
        color = (220, 60, 61) if fake else (10, 172, 35)  # RGB red / green
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{'FAKE' if fake else 'REAL'} {f.p_fake:.0%}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(th + base, y1)
        cv2.rectangle(out, (x1, ty - th - base), (x1 + tw, ty), color, -1)
        cv2.putText(out, text, (x1, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)
    return out


def resize_max_side(rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb
    s = max_side / max(h, w)
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- image
def analyze_image(rgb: np.ndarray, detector: FaceDetector, classifier: DeepfakeClassifier,
                  max_faces: int = 10, fallback_full_image: bool = True) -> ImageResult:
    faces: list[Face] = detector.detect(rgb, max_faces=max_faces)
    if not faces:
        if not fallback_full_image:
            return ImageResult([], float("nan"), used_full_image=False)
        p = float(classifier.predict_proba([rgb])[0])
        h, w = rgb.shape[:2]
        return ImageResult([FaceResult((0, 0, w, h), rgb, 0.0, p)], p, used_full_image=True)
    probs = classifier.predict_proba([f.crop for f in faces])
    results = [FaceResult(f.bbox, f.crop, f.score, float(p)) for f, p in zip(faces, probs)]
    return ImageResult(results, float(max(r.p_fake for r in results)))


# --------------------------------------------------------------------------- video
def video_info(path: str) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return float(fps), n


def sample_frames(path: str, n_frames: int = 16, max_side: int = 960,
                  max_seconds: float | None = None) -> tuple[list[tuple[int, float, np.ndarray]], float, float]:
    """Sample ``n_frames`` evenly spaced frames. Returns (frames, fps, duration_sec).

    Reads sequentially with grab()/retrieve() - slower than seeking but reliable across
    codecs where CAP_PROP_POS_FRAMES seeking is inaccurate.
    """
    fps, total = video_info(path)
    if total <= 0:  # some containers don't report a frame count: count it
        cap = cv2.VideoCapture(str(path))
        total = 0
        while cap.grab():
            total += 1
        cap.release()
    if total == 0:
        raise ValueError("Video contains no frames")
    usable = total if max_seconds is None else min(total, int(max_seconds * fps))
    targets = sorted(set(np.linspace(0, usable - 1, num=min(n_frames, usable)).round().astype(int).tolist()))
    target_set = set(targets)

    cap = cv2.VideoCapture(str(path))
    frames, idx = [], 0
    while idx <= targets[-1] and cap.grab():
        if idx in target_set:
            ok, bgr = cap.retrieve()
            if ok and bgr is not None:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames.append((idx, idx / fps, resize_max_side(rgb, max_side)))
        idx += 1
    cap.release()
    return frames, fps, total / fps


def analyze_video(path: str, detector: FaceDetector, classifier: DeepfakeClassifier,
                  n_frames: int = 16, aggregation: str = "mean", threshold: float = 0.5,
                  max_faces: int = 3, max_seconds: float | None = 60,
                  progress: Callable[[float, str], None] | None = None) -> VideoResult:
    progress = progress or (lambda *_: None)
    frames, fps, duration = sample_frames(path, n_frames, max_seconds=max_seconds)
    progress(0.1, f"Sampled {len(frames)} frames")

    # 1) detect faces on every sampled frame
    detected: list[list[Face]] = []
    for i, (_, _, rgb) in enumerate(frames):
        detected.append(detector.detect(rgb, max_faces=max_faces))
        progress(0.1 + 0.4 * (i + 1) / len(frames), f"Detecting faces {i + 1}/{len(frames)}")

    # 2) classify all crops in one batched pass (frames with no face -> whole frame)
    crops, owners = [], []
    for fi, faces in enumerate(detected):
        if faces:
            for f in faces:
                crops.append(f.crop)
                owners.append(fi)
        else:
            crops.append(frames[fi][2])
            owners.append(fi)
    progress(0.55, f"Classifying {len(crops)} crops")
    probs = classifier.predict_proba(crops)
    progress(0.95, "Aggregating")

    frame_results: list[FrameResult] = []
    k = 0
    for fi, (idx, t, rgb) in enumerate(frames):
        faces = detected[fi]
        if faces:
            fr = [FaceResult(f.bbox, f.crop, f.score, float(probs[k + j])) for j, f in enumerate(faces)]
            k += len(faces)
            res = ImageResult(fr, max(r.p_fake for r in fr))
        else:
            h, w = rgb.shape[:2]
            p = float(probs[k])
            k += 1
            res = ImageResult([FaceResult((0, 0, w, h), rgb, 0.0, p)], p, used_full_image=True)
        frame_results.append(FrameResult(idx, t, rgb, res))

    with_faces = [f for f in frame_results if not f.result.used_full_image]
    basis = with_faces or frame_results  # ignore face-less frames unless no frame has a face
    scores = [f.result.p_fake for f in basis]
    progress(1.0, "Done")
    return VideoResult(
        frames=frame_results,
        p_fake=aggregate(scores, aggregation),
        aggregation=aggregation,
        fps=fps,
        duration_sec=duration,
        frac_flagged=float(np.mean([s >= threshold for s in scores])),
        frames_without_faces=len(frame_results) - len(with_faces),
        scores=scores,
    )
