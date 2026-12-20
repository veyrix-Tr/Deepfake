"""Week 3: evaluate & compare the models on a small labelled benchmark.

Folder layout (images and/or videos, any mix):
    data/benchmark/real/*.jpg|*.mp4 ...
    data/benchmark/fake/*.jpg|*.mp4 ...

Usage:
    python scripts/evaluate.py --data data/benchmark --frames 8 --limit 50

Writes to reports/: scores.csv, REPORT.md, roc.png, confusion_<n>.png, failures_<n>.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,  # noqa: E402
                             recall_score, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deepfake_detector import (IMAGE_EXTS, MODEL_REGISTRY, VIDEO_EXTS, FaceDetector,  # noqa: E402
                               analyze_image, analyze_video, load_classifier, load_image_rgb)

COLORS = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (blue, orange, aqua)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"


def list_media(root: Path, limit: int | None) -> list[tuple[Path, int]]:
    items = []
    for label, sub in ((0, "real"), (1, "fake")):
        files = sorted(p for p in (root / sub).rglob("*") if p.suffix.lower() in IMAGE_EXTS | VIDEO_EXTS)
        if not files:
            sys.exit(f"No media found in {root / sub}")
        items += [(p, label) for p in files[:limit]]
    return items


def score_file(path: Path, det, clf, frames: int):
    """Return (p_fake, thumbnail crop) for one file."""
    if path.suffix.lower() in IMAGE_EXTS:
        res = analyze_image(load_image_rgb(path), det, clf)
        best = max(res.faces, key=lambda f: f.p_fake)
        return res.p_fake, best.crop
    vres = analyze_video(str(path), det, clf, n_frames=frames, aggregation="mean")
    top = max(vres.frames, key=lambda f: f.result.p_fake)
    return vres.p_fake, max(top.result.faces, key=lambda f: f.p_fake).crop


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c2c2c2")
    ax.tick_params(colors=INK2)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def plot_confusion(cm, title, path):
    fig, ax = plt.subplots(figsize=(4, 3.6))
    ax.imshow(cm, cmap="Blues", vmin=0)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                color="white" if v > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Real", "Fake"])
    ax.set_yticks([0, 1], ["Real", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc(curves, path):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.plot([0, 1], [0, 1], ls="--", color="#c2c2c2", lw=1)
    for (name, fpr, tpr, auc), c in zip(curves, COLORS):
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name} (AUC {auc:.2f})")
    ax.set_xlabel("False positive rate (real flagged as fake)")
    ax.set_ylabel("True positive rate (fakes caught)")
    ax.grid(color=GRID, lw=0.5)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_failures(df, thumbs, title, path, k=6):
    fp = df[(df.label == 0) & (df.pred == 1)].sort_values("p_fake", ascending=False).head(k)
    fn = df[(df.label == 1) & (df.pred == 0)].sort_values("p_fake").head(k)
    rows = [("False positive (real -> fake)", fp), ("False negative (fake -> real)", fn)]
    fig, axes = plt.subplots(2, k, figsize=(2 * k, 5.6), squeeze=False)
    for r, (name, sub) in enumerate(rows):
        for c in range(k):
            ax = axes[r][c]
            ax.axis("off")
            if c < len(sub):
                row = sub.iloc[c]
                ax.imshow(thumbs[row.file])
                ax.set_title(f"{Path(row.file).name[:16]}\nP(fake) {row.p_fake:.0%}", fontsize=7, color=INK)
        axes[r][0].text(-0.1, 0.5, name, transform=axes[r][0].transAxes, rotation=90,
                        ha="right", va="center", fontsize=8, color=INK2)
    fig.suptitle(title, fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/benchmark"))
    ap.add_argument("--out", type=Path, default=Path("reports"))
    ap.add_argument("--frames", type=int, default=8, help="frames sampled per video")
    ap.add_argument("--limit", type=int, default=None, help="max files per class")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    items = list_media(args.data, args.limit)
    n_real = sum(1 for _, l in items if l == 0)
    print(f"{len(items)} files ({n_real} real, {len(items) - n_real} fake)")
    args.out.mkdir(parents=True, exist_ok=True)
    det = FaceDetector()

    all_rows, summary, curves = [], [], []
    for mi, name in enumerate(MODEL_REGISTRY):
        print(f"\n== {name}")
        clf = load_classifier(name)
        rows, thumbs = [], {}
        for i, (path, label) in enumerate(items, 1):
            try:
                p, thumb = score_file(path, det, clf, args.frames)
            except Exception as exc:
                print(f"  skip {path.name}: {exc}")
                continue
            thumbs[str(path)] = thumb
            rows.append({"model": name, "file": str(path), "label": label, "p_fake": p})
            print(f"  [{i}/{len(items)}] {'fake' if label else 'real'}  P(fake)={p:.3f}  {path.name}")
        df = pd.DataFrame(rows)
        df["pred"] = (df.p_fake >= args.threshold).astype(int)
        y, yp, s = df.label, df.pred, df.p_fake
        cm = confusion_matrix(y, yp, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        auc = roc_auc_score(y, s) if y.nunique() == 2 else float("nan")
        summary.append({
            "model": name, "n": len(df), "accuracy": accuracy_score(y, yp),
            "precision": precision_score(y, yp, zero_division=0), "recall": recall_score(y, yp, zero_division=0),
            "f1": f1_score(y, yp, zero_division=0), "false_positive_rate": fp / max(1, fp + tn), "roc_auc": auc,
        })
        if y.nunique() == 2:
            fpr, tpr, _ = roc_curve(y, s)
            curves.append((name, fpr, tpr, auc))
        plot_confusion(cm, name, args.out / f"confusion_{mi + 1}.png")
        plot_failures(df, thumbs, f"Failure cases - {name}", args.out / f"failures_{mi + 1}.png")
        all_rows.append(df)

    pd.concat(all_rows).to_csv(args.out / "scores.csv", index=False)
    if curves:
        plot_roc(curves, args.out / "roc.png")
    sm = pd.DataFrame(summary)

    md = [f"# Evaluation report\n",
          f"Dataset: `{args.data}` - {n_real} real, {len(items) - n_real} fake files. "
          f"Threshold {args.threshold}. Videos: {args.frames} frames, mean aggregation.\n",
          "| Model | N | Accuracy | Precision | Recall | F1 | False-pos. rate | ROC-AUC |",
          "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(f"| {r['model']} | {r['n']} | {r['accuracy']:.1%} | {r['precision']:.1%} | {r['recall']:.1%} | "
                  f"{r['f1']:.3f} | {r['false_positive_rate']:.1%} | {r['roc_auc']:.3f} |")
    md += ["", "## ROC curves", "![ROC](roc.png)", ""]
    for i, name in enumerate(MODEL_REGISTRY, 1):
        md += [f"## {name}", f"![confusion](confusion_{i}.png)", f"![failures](failures_{i}.png)", ""]
    md += ["## Observations", "_Write what you notice in the failure galleries: compression, lighting, "
           "profile faces, low resolution, generator type..._"]
    (args.out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
    print("\n" + sm.to_string(index=False))
    print(f"\nReport written to {(args.out / 'REPORT.md').resolve()}")


if __name__ == "__main__":
    main()
