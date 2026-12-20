"""Week 3 tinker twist: adapt a pre-trained ViT to DFDC with a *linear probe*.

The ViT stays frozen (no GPU needed). We turn each face crop into a 768-number
embedding and train a logistic regression on top: Real (0) vs Fake (1).

Usage (training videos must NOT overlap the benchmark):
    python scripts/download_benchmark.py --n 600 --out data/train --exclude data/benchmark --seed 1
    python scripts/train_probe.py --data data/train

Saves models/dfdc_probe.joblib -> appears automatically in the app and in evaluate.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepfake_detector import FaceDetector, sample_frames  # noqa: E402
from deepfake_detector.models import PROBE_PATH, DeepfakeClassifier  # noqa: E402

BACKBONE = "dima806/deepfake_vs_real_image_detection"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/train"))
    ap.add_argument("--frames", type=int, default=8, help="frames per training video")
    ap.add_argument("--backbone", default=BACKBONE)
    args = ap.parse_args()

    det, backbone = FaceDetector(), DeepfakeClassifier(args.backbone)
    crops, y, groups = [], [], []
    videos = [(p, l) for l, sub in ((0, "real"), (1, "fake")) for p in sorted((args.data / sub).glob("*.mp4"))]
    for vi, (path, label) in enumerate(videos, 1):
        frames, _, _ = sample_frames(str(path), args.frames)
        for _, _, rgb in frames:
            faces = det.detect(rgb, max_faces=1)
            if faces:
                crops.append(faces[0].crop)
                y.append(label)
                groups.append(vi)  # all frames of one video share a group -> no leakage in CV
        print(f"\rExtracting faces: {vi}/{len(videos)} videos, {len(crops)} crops", end="")
    print()

    X = backbone.embed(crops)
    y, groups = np.array(y), np.array(groups)
    # Pick the regularisation strength C with 5-fold cross-validation, split by video
    best = None
    for C in (0.003, 0.01, 0.03, 0.1, 0.3):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
        p = cross_val_predict(clf, X, y, groups=groups, cv=GroupKFold(5), method="predict_proba")[:, 1]
        vid_p = {g: p[groups == g].mean() for g in np.unique(groups)}
        vid_y = {g: y[groups == g][0] for g in np.unique(groups)}
        yy, pp = np.array([vid_y[g] for g in vid_p]), np.array(list(vid_p.values()))
        auc, acc = roc_auc_score(yy, pp), ((pp >= 0.5) == yy).mean()
        print(f"C={C:<6} cross-validated per video: accuracy {acc:.1%}, ROC-AUC {auc:.3f}")
        if best is None or auc > best[0]:
            best = (auc, C, clf)
    print(f"Using C={best[1]}")
    clf = best[2]

    clf.fit(X, y)
    PROBE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"backbone": args.backbone, "sklearn": clf}, PROBE_PATH)
    print(f"Saved {PROBE_PATH}")


if __name__ == "__main__":
    main()
