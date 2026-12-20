"""Week 1 milestone: load a video (or image), sample frames, and save face crops.

Usage:
    python scripts/extract_faces.py path/to/video.mp4 --frames 16 --out output/faces
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepfake_detector import IMAGE_EXTS, FaceDetector, load_image_rgb, sample_frames  # noqa: E402


def save_rgb(path: Path, rgb) -> None:
    ok, buf = cv2.imencode(path.suffix, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        buf.tofile(str(path))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media", type=Path)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("output/faces"))
    args = ap.parse_args()

    det = FaceDetector()
    print(f"Face detector backend: {det.backend}")
    args.out.mkdir(parents=True, exist_ok=True)

    if args.media.suffix.lower() in IMAGE_EXTS:
        frames = [(0, 0.0, load_image_rgb(args.media))]
    else:
        frames, fps, dur = sample_frames(str(args.media), args.frames)
        print(f"Video: {dur:.1f}s @ {fps:.1f} fps -> sampled {len(frames)} frames")

    total = 0
    for idx, t, rgb in frames:
        faces = det.detect(rgb)
        for j, f in enumerate(faces):
            save_rgb(args.out / f"frame{idx:06d}_face{j}.jpg", f.crop)
        total += len(faces)
        print(f"  frame {idx:6d} (t={t:6.2f}s): {len(faces)} face(s)")
    print(f"Saved {total} face crops to {args.out.resolve()}")


if __name__ == "__main__":
    main()
