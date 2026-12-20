"""Fast tests that don't download any model. Run: pytest -q"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepfake_detector.faces import expand_box  # noqa: E402
from deepfake_detector.models import resolve_fake_indices  # noqa: E402
from deepfake_detector.pipeline import aggregate, analyze_image, sample_frames, verdict  # noqa: E402


def test_label_resolution():
    assert resolve_fake_indices({0: "Realism", 1: "Deepfake"}) == [1]
    assert resolve_fake_indices({"0": "Real", "1": "Fake"}) == [1]
    assert resolve_fake_indices({0: "real", 1: "ai"}) == [1]
    assert resolve_fake_indices({0: "LABEL_0", 1: "LABEL_1"}, fake_labels=["LABEL_0"]) == [0]
    with pytest.raises(ValueError):
        resolve_fake_indices({0: "LABEL_0", 1: "LABEL_1"})


def test_verdict_and_aggregate():
    assert verdict(0.9) == "FAKE" and verdict(0.1) == "REAL" and verdict(0.55) == "UNCERTAIN"
    s = [0.1, 0.2, 0.9, 0.8]
    assert aggregate(s, "mean") == pytest.approx(0.5)
    assert aggregate(s, "max") == 0.9
    assert aggregate(s, "top-25% mean") == 0.9


def test_expand_box_is_clipped():
    assert expand_box(0, 0, 100, 100, 120, 120, margin=0.5) == (0, 0, 120, 120)
    x1, y1, x2, y2 = expand_box(50, 50, 20, 40, 1000, 1000, margin=0.0)
    assert (x2 - x1, y2 - y1) == (40, 40)


def test_sample_frames(tmp_path):
    path = str(tmp_path / "v.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for i in range(30):
        w.write(np.full((48, 64, 3), i * 8, np.uint8))
    w.release()
    frames, fps, dur = sample_frames(path, n_frames=5)
    assert [f[0] for f in frames] == [0, 7, 14, 22, 29]
    assert fps == pytest.approx(10) and dur == pytest.approx(3.0)


class FakeDetector:
    def detect(self, rgb, max_faces=10):
        return []


class FakeClassifier:
    def predict_proba(self, images):
        return np.full(len(images), 0.7)


def test_no_face_falls_back_to_full_image():
    res = analyze_image(np.zeros((50, 50, 3), np.uint8), FakeDetector(), FakeClassifier())
    assert res.used_full_image and res.p_fake == pytest.approx(0.7)
