---
title: Deepfake Detector
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Deepfake Detection Web App

Upload an image or short video -> faces are detected and cropped -> a Vision Transformer scores each face for
the probability that it is **AI-manipulated** -> you get a REAL / UNCERTAIN / FAKE verdict, per-face boxes,
and for videos a suspicion-over-time chart.

**Live demo:** _add your HF Spaces / Streamlit Cloud link here_ | **Demo video:** _add link_

**New to data science?** Start with the full learning guide: [docs/LEARN.md](docs/LEARN.md). It covers the concepts, a code walkthrough, results, the hardest problems, interview Q&A, and video links.

## Pipeline

```
image / video -> sample N frames (OpenCV) -> detect faces (MediaPipe, YuNet backup)
             -> crop each face + 25% margin -> ViT classifier -> P(fake) per face
             -> image: max over faces  |  video: mean over frames -> verdict
```

| Step | File |
|---|---|
| Face detection & cropping | `deepfake_detector/faces.py` |
| Pre-trained HuggingFace models + linear probe | `deepfake_detector/models.py` |
| Image/video analysis, aggregation, verdict | `deepfake_detector/pipeline.py` |
| Streamlit web app | `app.py` |

Models compared:
1. [`prithivMLmods/Deep-Fake-Detector-v2-Model`](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model) (ViT, off the shelf)
2. [`dima806/deepfake_vs_real_image_detection`](https://huggingface.co/dima806/deepfake_vs_real_image_detection) (ViT, off the shelf)
3. **DFDC-tuned linear probe**: model 2's frozen ViT features + logistic regression trained in this repo
   on 1,200 DFDC videos, 8 frames each (`scripts/train_probe.py`). CPU-only, about 20 minutes.

## Results

Held-out test set: 50 real + 50 fake DFDC videos (none used in training), 8 frames per video, threshold 0.5.

| Model | Accuracy | Precision | Recall (fakes caught) | False-positive rate | ROC-AUC |
|---|---|---|---|---|---|
| prithivMLmods ViT v2 (off the shelf) | 47% | 29% | 4% | 10% | 0.55 |
| dima806 ViT (off the shelf) | 45% | 47% | 86% | 96% | 0.41 |
| **DFDC-tuned linear probe** | **89%** | **91%** | **86%** | **8%** | **0.95** |

**Takeaway:** both off-the-shelf models are at coin-flip level on compressed real-world video. One misses
almost every fake, the other flags almost every real face. Training only a logistic-regression head on
in-domain data, with no GPU, raised accuracy from ~46% to 89%. Full report with ROC curves, confusion matrices and
failure galleries: [`reports/REPORT.md`](reports/REPORT.md). Failures cluster on dark, blurry, or
glasses-wearing faces.

## Run it locally

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Models download from HuggingFace the first time (~340 MB each).

### Reproduce the evaluation
```bash
python scripts/download_benchmark.py --n 50 --out data/benchmark                                    # test set
python scripts/download_benchmark.py --n 200 --out data/train --exclude data/benchmark --seed 1     # train set
python scripts/train_probe.py --data data/train
python scripts/evaluate.py --data data/benchmark --frames 8        # -> reports/REPORT.md
pytest -q                                                          # unit tests
```
Data: [`dfb-data/deep-fake-detection-cropped`](https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped),
face-cropped clips from Meta's Deepfake Detection Challenge (DFDC). Public, no login needed.

Week 1 milestone (frames -> face crops): `python scripts/extract_faces.py video.mp4 --out output/faces`.
Learning notebook: `notebooks/week1_foundations.ipynb` (open in Google Colab).

## Deploy

**HuggingFace Spaces (recommended)**
1. Create a Space at huggingface.co/new-space, choose **Docker -> Blank**.
2. Push this repo to it (`git remote add space https://huggingface.co/spaces/<you>/<space>` then `git push space main`).
   The YAML header at the top of this README and the `Dockerfile` configure it. The first build takes ~5-10 min.

**Streamlit Community Cloud**
1. Push the repo to GitHub.
2. share.streamlit.io -> New app -> pick the repo, main file `app.py`, Python 3.12 -> Deploy.

Both need `models/dfdc_probe.joblib` committed (23 KB) for the probe to show up.

## Limitations

- Detectors only know the fakes they were trained on. New generators, filters, heavy compression or
  low resolution can fool them (see the off-the-shelf results above).
- The probe was trained and tested on DFDC only. Expect lower accuracy on other sources (e.g. Celeb-DF, diffusion images).
  DFDC fakes are made from real videos of the same paid actors, so actors can overlap between train and test.
- Scores are not calibrated probabilities. A FAKE verdict is evidence, not proof. Don't use it to accuse real people.

## Credits

| Part | Source | Ours? |
|---|---|---|
| Pipeline, web app, evaluation, video aggregation | This project | Yes |
| DFDC-tuned linear probe (`models/dfdc_probe.joblib`) | Trained in this project (`scripts/train_probe.py`) | Yes |
| ViT deepfake classifiers | [prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model), [dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection) | No, pre-trained, used as-is (the probe reuses dima806's frozen features) |
| Face detectors | Google MediaPipe Face Detector, OpenCV YuNet | No |
| Data | DFDC (Meta), via [dfb-data/deep-fake-detection-cropped](https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped) | No |

