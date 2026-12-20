# 2-minute demo video script

Record your screen with OBS, or with Windows' **Win + Alt + R**. Keep the app open in a browser tab beforehand
and pick 1 real + 1 fake clip from `data/benchmark/` in advance (choose ones the probe gets right,
and one it gets wrong, for honesty).

| Time | Show | Say |
|---|---|---|
| 0:00-0:15 | App title page | "Deepfakes are everywhere. I built a web app that checks whether a face image or short video is real or AI-manipulated." |
| 0:15-0:40 | **Image tab**: upload a photo | "It first finds faces with MediaPipe, crops them, and sends each crop to a Vision Transformer from HuggingFace. You get a box per face and a fake probability." |
| 0:40-1:10 | **Video tab**: upload a fake DFDC clip | "For video, it samples 16 frames, scores the face in each, and averages over time. This chart shows suspicion frame by frame; here are the most suspicious frames." |
| 1:10-1:30 | **Compare models tab** | "I compared three models. The two off-the-shelf ones were near coin-flip on real-world compressed video..." |
| 1:30-1:50 | `reports/REPORT.md` (ROC + confusion matrix) | "...so I trained a linear probe on 1,200 DFDC videos. It raised accuracy from about 47% to 89% on a held-out test set. Here's where it still fails." |
| 1:50-2:00 | README / GitHub | "It's deployed on Streamlit Cloud at deepfake-dtctr.streamlit.app; the code and accuracy notes are on GitHub. Scores are evidence, not proof." |
