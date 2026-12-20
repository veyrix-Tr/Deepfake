"""Download a small random subset of DFDC face-cropped videos (public, no login needed).

Source: https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped
        (clips from Meta's Deepfake Detection Challenge, ~300 KB each)

Usage:
    python scripts/download_benchmark.py --n 50 --out data/benchmark
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

REPO = "dfb-data/deep-fake-detection-cropped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="videos per class")
    ap.add_argument("--out", type=Path, default=Path("data/benchmark"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", type=Path, default=None,
                    help="skip videos already in this folder (keeps train and test sets separate)")
    args = ap.parse_args()

    skip = {p.name for p in args.exclude.rglob("*.mp4")} if args.exclude else set()
    files = list_repo_files(REPO, repo_type="dataset")
    rng = random.Random(args.seed)
    for cls in ("Real", "Fake"):
        pool = sorted(f for f in files if f"/{cls}/" in f and f.endswith(".mp4") and Path(f).name not in skip)
        picked = rng.sample(pool, min(args.n, len(pool)))
        dest = args.out / cls.lower()
        dest.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(picked, 1):
            target = dest / Path(f).name
            if not target.exists():
                shutil.copy(hf_hub_download(REPO, f, repo_type="dataset"), target)
            print(f"\r{cls}: {i}/{len(picked)}", end="")
        print()
    print(f"Done -> {args.out.resolve()}")


if __name__ == "__main__":
    main()
