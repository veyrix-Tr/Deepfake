"""Deepfake detection: face extraction + pre-trained classifiers for images and short videos."""
from .faces import Face, FaceDetector, load_image_rgb
from .models import DEFAULT_MODEL, MODEL_REGISTRY, DeepfakeClassifier, load_classifier
from .pipeline import (AGGREGATIONS, ImageResult, VideoResult, aggregate, analyze_image,
                       analyze_video, draw_faces, sample_frames, verdict)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

__all__ = [
    "Face", "FaceDetector", "load_image_rgb", "DEFAULT_MODEL", "MODEL_REGISTRY", "DeepfakeClassifier",
    "load_classifier", "AGGREGATIONS", "ImageResult", "VideoResult", "aggregate", "analyze_image",
    "analyze_video", "draw_faces", "sample_frames", "verdict", "IMAGE_EXTS", "VIDEO_EXTS",
]
