# Learning Guide: Deepfake Detection from Zero

This file explains **everything** in this project for someone who has never done data science:
the ideas, the code, the results, what went wrong, and the questions an interviewer would ask.

How to use it:
- **Reading it yourself:** go top to bottom. Each part builds on the last. Watch the linked videos when a topic is new.
- **With an AI tutor:** copy the prompt in [Part 10](#part-10-use-this-file-with-an-ai-tutor) and paste this whole file after it.

---

## Contents
1. [The problem in one page](#part-1-the-problem-in-one-page)
2. [Foundations you need (with videos)](#part-2-foundations-you-need)
3. [How the pipeline works, step by step](#part-3-how-the-pipeline-works)
4. [Walking through the code, file by file](#part-4-walking-through-the-code)
5. [Measuring if it works: evaluation metrics](#part-5-measuring-if-it-works)
6. [What happened: the real results and why](#part-6-what-happened-the-real-results)
7. [The hardest parts (and how they were solved)](#part-7-the-hardest-parts)
8. [Interview questions with answers](#part-8-interview-questions-with-answers)
9. [Exercises to make it your own](#part-9-exercises)
10. [Use this file with an AI tutor](#part-10-use-this-file-with-an-ai-tutor)
11. [Glossary](#part-11-glossary)
12. [All resources in one place](#part-12-all-resources)

---

## Part 1: The problem in one page

A **deepfake** is an image or video where a person's face has been generated or swapped by AI.
We want a program that answers: *"Is the face in this media real or AI-manipulated?"*

That is a **binary classification** problem: every input gets one of two labels, Real (0) or Fake (1).
Instead of a hard yes/no, our model outputs a **probability** `P(fake)` between 0 and 1, and we pick a
**threshold** (0.5) to turn it into a decision.

Why faces first? Deepfake methods change *the face*, not the background. If we feed the model the whole
frame, most pixels are irrelevant. So we **find the face, crop it, and only classify the crop**.

Why not train our own giant model? Training a Vision Transformer from scratch needs millions of images and
expensive GPUs. Instead we use **transfer learning**: start from models that other people already trained,
and adapt them a little.

The whole project in one line:

```
media -> pick frames -> find faces -> crop -> pre-trained model -> P(fake) per face -> combine -> verdict
```

---

## Part 2: Foundations you need

### 2.1 Python basics
You need: variables, lists, dicts, functions, loops, classes, `import`, and reading error messages.
- Video: [Learn Python - Full Course for Beginners (freeCodeCamp)](https://www.youtube.com/watch?v=rfscVS0vtbw). Watch the first 2 hours.

### 2.2 Images are numbers
A colour image is a 3-D grid of numbers: **height x width x 3** (Red, Green, Blue). Each number is 0-255.
A 1080p frame is `1080 x 1920 x 3` = about 6 million numbers.

```python
import cv2
img = cv2.imread("face.jpg")      # numpy array, shape (H, W, 3)
print(img.shape, img[0, 0])       # e.g. (512, 512, 3) [125 137 226]
```

Watch out: **OpenCV loads images as BGR, not RGB.** Every file in this project converts to RGB right after loading
(`cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)`). Forgetting this makes faces look blue and confuses models.

- Video: [OpenCV Course - Full Tutorial with Python (freeCodeCamp)](https://www.youtube.com/watch?v=oXlwWbU8l2o). The first hour covers reading images and video.

### 2.3 Video is a list of images
A video is just frames shown quickly, for example 30 frames per second (**fps**). A 5-second clip at 30 fps = 150 frames.
We don't need all 150; consecutive frames are almost identical. We **sample** N frames spread evenly through the video.

### 2.4 Tensors
A **tensor** is PyTorch's version of a numpy array that can live on a GPU. Neural networks want images shaped
**(batch, channels, height, width)**, for example `(16, 3, 224, 224)` for 16 images, as floats, usually normalised
to roughly -1..1. The HuggingFace *image processor* does this conversion for us.

- Tutorial: [PyTorch 60-Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html). Do the Tensors section.
- Video: [PyTorch for Deep Learning - Full Course (freeCodeCamp)](https://www.youtube.com/watch?v=V_xro1bcAuA). Long; the first 2-3 hours are plenty.

### 2.5 Neural networks
A neural network is a function with millions of adjustable numbers (**weights**). Training means showing it
examples with correct answers and nudging the weights to reduce the error (**loss**), using **gradient descent**
and **backpropagation**.

- Watch: 3Blue1Brown, [But what is a neural network?](https://www.youtube.com/watch?v=aircAruvnKk),
  [Gradient descent](https://www.youtube.com/watch?v=IHZwWFHWa-w),
  [Backpropagation, intuitively](https://www.youtube.com/watch?v=Ilg3gGewQ5U)
  (full playlist: [Neural networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi)).
- Going deeper (optional): Andrej Karpathy, [Neural Networks: Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

### 2.6 CNNs (Convolutional Neural Networks)
A CNN slides small learned filters over the image. Early layers detect edges, middle layers textures and
parts (eyes, mouth), late layers whole objects. CNNs were the standard for images from 2012 to about 2020.
- Watch: 3Blue1Brown, [But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA)

### 2.7 Vision Transformers (ViT), the models used here
A ViT cuts the image into **16x16 pixel patches** (a 224x224 image gives 14x14 = 196 patches), turns each patch
into a vector, and uses **attention** so every patch can look at every other patch. A special extra token called
**[CLS]** collects a summary of the whole image. A final linear layer turns the [CLS] vector (768 numbers) into
class scores called **logits**.

- Watch: 3Blue1Brown, [Transformers, the tech behind LLMs](https://www.youtube.com/watch?v=wjZofJX0v4M) and
  [Attention in transformers, step-by-step](https://www.youtube.com/watch?v=eMlx5fFNoYc).
- Paper explained: Yannic Kilcher, [An Image is Worth 16x16 Words](https://www.youtube.com/watch?v=TrdevFK_am4).

### 2.8 Softmax: logits to probabilities
Logits can be any numbers, like `[2.1, -0.3]`. **Softmax** turns them into probabilities that add up to 1:
`exp(2.1) / (exp(2.1) + exp(-0.3)) = 0.92`. So P(class 0) = 0.92 and P(class 1) = 0.08.

### 2.9 Transfer learning and the linear probe
**Transfer learning** = reuse a model trained on one task for another. Three levels, from cheapest to most powerful:
1. **Use as-is** (zero-shot): just run the pre-trained deepfake model. *(Week 2 of this project.)*
2. **Linear probe**: freeze the model, use its [CLS] vector as a "description" of the face, and train only a small
   **logistic regression** on top with your own data. Cheap: runs on a laptop CPU. *(Week 3 of this project.)*
3. **Full fine-tuning**: retrain all the weights on your data. Best results, needs a GPU. *(A good next step.)*

### 2.10 Logistic regression
The simplest classifier: compute a weighted sum of the inputs, then squash it through a sigmoid curve to get a
probability between 0 and 1. With 768 inputs (the [CLS] vector) it learns 768 weights + 1 bias.
- Watch: StatQuest, [Logistic Regression](https://www.youtube.com/watch?v=yIYKR4sgzI8)

### 2.11 Regularisation (the `C` parameter)
With 768 inputs and only ~1,000 training videos, the model can **memorise** the training data instead of learning
general patterns (**overfitting**). Regularisation punishes large weights to keep the model simple. In scikit-learn,
**smaller C = stronger regularisation**.
- Watch: StatQuest, [Bias and Variance](https://www.youtube.com/watch?v=EuBBz3bI-aA) and
  [Regularization: Ridge (L2)](https://www.youtube.com/watch?v=Q81RR3yKn30)

---

## Part 3: How the pipeline works

### Step 1: Read the media
- **Image:** decode the uploaded bytes with OpenCV into an RGB array.
- **Video:** sample N frames (default 16) evenly spaced across the first 30 seconds.

### Step 2: Detect faces
- Main detector: **MediaPipe Face Detector** (Google). Fast and accurate for close and medium-distance faces.
- Backup: **OpenCV YuNet**, a small neural-network detector. Used when MediaPipe finds nothing
  (for example, small faces far from the camera).
- Last resort: **OpenCV Haar cascade**, a classic 2001 method, only if YuNet can't be loaded.

### Step 3: Crop with a margin
The detector's box is tight around the face. We make it **square** and **25% bigger**. Why? Face-swap
deepfakes paste a generated face onto a real head, and the **blending boundary** (jawline, hairline, ears) is
where artifacts often hide. The models were also trained on crops with some margin, so matching that helps.

### Step 4: Classify each crop
Each crop is resized to 224x224, normalised, and passed through a ViT. Softmax gives P(fake).
Different models name their classes differently ("Fake", "Deepfake", "Realism"...), so the code finds the
"fake" class by **keyword matching** on the label names.

### Step 5: Combine scores
- **Image:** `P(fake) = max over all faces`. One fake face is enough to flag the image.
- **Video:** `P(fake) = mean over frames`. Frames with no face are ignored, unless no frame had a face.
  Other options in the app: median, max, and top-25% mean (useful when only part of a video is manipulated).

### Step 6: Verdict
With threshold 0.5 and an "uncertain band" of +/-0.1:
- `P >= 0.6` -> **FAKE**
- `P <= 0.4` -> **REAL**
- in between -> **UNCERTAIN**

The UNCERTAIN zone exists because being honest about doubt beats a confident wrong answer.

---

## Part 4: Walking through the code

```
deepfake/
  app.py                      the Streamlit web app (the UI)
  deepfake_detector/
    faces.py                  face detection + cropping
    models.py                 loading HuggingFace models, P(fake), the linear probe
    pipeline.py               image/video analysis, aggregation, verdicts, drawing boxes
  scripts/
    extract_faces.py          Week 1: video -> face crop images
    download_benchmark.py     downloads DFDC clips from HuggingFace
    evaluate.py               Week 3: accuracy report, charts, failure gallery
    train_probe.py            Week 3: trains the linear probe
  notebooks/week1_foundations.ipynb   Colab notebook for Week 1
  models/dfdc_probe.joblib    the trained probe (small file)
  reports/                    evaluation results (REPORT.md + charts)
  tests/test_pipeline.py      unit tests (no model download needed)
```

### `faces.py`
- `expand_box(...)`: turns a tight `(x, y, w, h)` box into a square box with margin, **clipped** so it never goes
  outside the image. Clipping matters: negative indices in numpy wrap around and would give garbage crops.
- `FaceDetector.__init__`: loads MediaPipe plus YuNet as the backup (Haar only if YuNet fails). Both model files
  (~230 KB each) download automatically on first use.
- `FaceDetector.detect(rgb)`: returns a list of `Face(bbox, crop, score)`, **biggest face first** (the biggest face
  is usually the subject of the video).
- `load_image_rgb(...)`: uses `np.fromfile` + `cv2.imdecode` instead of `cv2.imread`, because `cv2.imread` fails on
  Windows paths with non-English characters.

### `models.py`
- `MODEL_REGISTRY`: display name -> HuggingFace model id. Adding a model is one line.
- `resolve_fake_indices(id2label)`: finds which output classes mean "fake" by keyword. Raises an error
  rather than guessing if labels are unclear (like `LABEL_0` / `LABEL_1`).
- `DeepfakeClassifier.predict_proba(images)`: processes images in **batches of 16** (faster than one at a time),
  inside `torch.inference_mode()` (no gradients needed, so it saves memory and time).
- `DeepfakeClassifier.embed(images)`: returns the 768-number [CLS] vector instead of the prediction. Used by the probe.
- `ProbeClassifier`: frozen ViT `embed()` -> scikit-learn logistic regression -> P(fake).

### `pipeline.py`
- `sample_frames(path, n)`: computes evenly spaced frame numbers with `np.linspace`, then reads the video **in order**
  using `grab()` (fast skip) and `retrieve()` (decode only the frames we want). It doesn't use `CAP_PROP_POS_FRAMES`
  seeking, because seeking is inaccurate for many video codecs.
- `analyze_image(...)`: detect -> classify all crops in one batch -> max.
- `analyze_video(...)`: detect faces on all frames first, then classify **every crop from every frame in one batched
  call**, then aggregate.
- `aggregate(scores, method)`, `verdict(p, threshold, band)`, `draw_faces(...)`: small helpers.

### `app.py`
- `@st.cache_resource` keeps the model in memory, so it loads once, not on every click.
  Streamlit re-runs the whole script on every interaction, so without caching each click would reload a 340 MB model.
- Four tabs: Image, Video (with a suspicion-over-time chart and the most suspicious frames), Compare models, How it works.
- Uploaded videos are written to a temporary file (OpenCV needs a file path) and deleted afterwards.

### `train_probe.py`
1. For each training video, sample 8 frames and crop the largest face.
2. Turn every crop into a 768-number embedding with the frozen ViT.
3. Try 5 values of `C`; for each, run **5-fold cross-validation split by video** (`GroupKFold`).
4. Keep the best `C`, train on all data, save to `models/dfdc_probe.joblib`.

### `evaluate.py`
Runs every model on `data/benchmark/{real,fake}`, then writes accuracy, precision, recall, F1, false-positive rate,
ROC-AUC, confusion matrices, an ROC chart, and a **failure gallery** (the worst false positives and false negatives).

---

## Part 5: Measuring if it works

Watch first: StatQuest, [The Confusion Matrix](https://www.youtube.com/watch?v=Kdsp6soqA7o),
[Sensitivity and Specificity](https://www.youtube.com/watch?v=vP06aMoz4v8),
[ROC and AUC](https://www.youtube.com/watch?v=4jRBRDbJemM),
[Cross Validation](https://www.youtube.com/watch?v=fSytzGwwBVw).

### The confusion matrix
|  | Predicted Real | Predicted Fake |
|---|---|---|
| **Actually Real** | True Negative (TN) | **False Positive (FP)**: real person accused of being fake |
| **Actually Fake** | **False Negative (FN)**: a fake slips through | True Positive (TP) |

### The metrics
| Metric | Formula | Plain English |
|---|---|---|
| Accuracy | (TP+TN) / all | How often is it right? Misleading if classes are unbalanced. |
| Precision | TP / (TP+FP) | When it says "fake", how often is it really fake? |
| Recall (sensitivity) | TP / (TP+FN) | Of all the fakes, how many did it catch? |
| False-positive rate | FP / (FP+TN) | Of all real videos, how many were wrongly flagged? |
| F1 | 2·P·R / (P+R) | One number balancing precision and recall. |
| ROC-AUC | area under ROC curve | Chance that a random fake scores higher than a random real. 0.5 = coin flip, 1.0 = perfect. **Doesn't depend on the threshold.** |

### Why accuracy alone can lie
A model that says "FAKE" for everything gets 50% accuracy on a balanced set and catches 100% of fakes (recall = 100%),
but its false-positive rate is also 100%. That is almost exactly what one of the off-the-shelf models did (Part 6).
**Always look at several metrics together.**

### Data leakage, the #1 beginner mistake
**Leakage** means information from the test set sneaks into training, so the score looks better than reality.
Two kinds this project guards against:
1. **Same video in train and test.** `download_benchmark.py --exclude data/benchmark` guarantees no test video is in training.
2. **Frames of the same video split across folds.** Frames from one video look nearly identical. If frame 1 is in
   training and frame 2 in validation, the model "recognises" the video instead of detecting fakes. `GroupKFold`
   keeps all frames of a video in the same fold.

One leak we **can't** fully remove: DFDC fakes are made *from* real videos of the same paid actors, so the same
person can appear in training and test. A truly fair test would use different people or a different dataset.

### How sure are we about "89%"?
The test set has only 100 videos. The standard error of an accuracy *p* on *n* samples is `sqrt(p(1-p)/n)` =
`sqrt(0.89 x 0.11 / 100)` = about 3%, so the 95% range is roughly **83% to 95%**. With small test sets, report ranges,
not just one number.

---

## Part 6: What happened: the real results

### The data
**DFDC** (Deepfake Detection Challenge) was released by Meta with AWS and Microsoft for a 2019-2020 Kaggle
competition. We used a public HuggingFace mirror of face-cropped clips
([dfb-data/deep-fake-detection-cropped](https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped)),
about 3,300 clips of ~5 seconds each.
- **Test set:** 50 real + 50 fake, never used for training.
- **Training set:** 600 real + 600 fake, 8 frames each -> 7,718 face crops.

### The results (test set, threshold 0.5)
| Model | Accuracy | Precision | Recall | False-pos. rate | ROC-AUC |
|---|---|---|---|---|---|
| prithivMLmods ViT v2 (off the shelf) | 47% | 29% | 4% | 10% | 0.55 |
| dima806 ViT (off the shelf) | 45% | 47% | 86% | 96% | 0.41 |
| **Linear probe trained here** | **89%** | **91%** | **86%** | **8%** | **0.95** |

### What these numbers mean
- **Both off-the-shelf models are at coin-flip level.** One almost never says fake (catches 4%); the other almost
  always says fake (flags 96% of real people). An AUC of 0.41 is even slightly *worse* than random.
- **Why?** **Domain shift.** These models were trained on clean, high-resolution still images. DFDC is low-resolution,
  compressed video of ordinary people in ordinary lighting. The model learned "what fakes looked like *in its
  training data*", which turned out not to be "what fakes look like in general".
- **The fix:** the probe uses the same frozen dima806 ViT, but learns a new decision rule from in-domain data. The
  ViT's features *did* contain useful information; the original classification head was just tuned for different data.
- **More data helped:** with 400 training videos (4 frames each) the probe reached 81%; with 1,200 videos
  (8 frames each) it reached 89%, and false positives halved from 16% to 8%.
- **Cross-validation vs test:** cross-validation on the training data said 84%, while the test said 89%. That gap is
  normal noise with a 100-video test set (see the +/-6% range above). It does not mean the model got better on the test.

### Where it still fails (see `reports/failures_3.png`)
Dark or low-contrast faces, heavy blur, glasses with reflections, faces turned to the side, and very small faces.

---

## Part 7: The hardest parts

These are real problems hit while building this. **Interviewers love "what was hardest" stories.** Use them.

### 1. The pre-trained models simply didn't work on real data (the biggest one)
Running both HuggingFace models on DFDC gave ~46% accuracy. The first suspicion was a **bug** in our code: wrong
colours (BGR/RGB), wrong crop, or wrong label mapping. To rule that out:
- Looked at the actual face crops in the failure gallery. They were correct faces.
- Checked the label mapping by printing `id2label`: "Realism/Deepfake" and "Real/Fake" were mapped correctly.
- Probed the models with controlled inputs: random noise, black images, flipped images.

Findings: the prithivMLmods model gives 0.54-0.78 "fake" for *everything*, even random noise, so it barely
discriminates. The dima806 model is extremely **crop-sensitive**: the same photo scored 0.4% fake as a full image and
98% fake as a face crop. Conclusion: not a bug, but **domain shift**. Fix: the linear probe (Part 6).
**Lesson:** never trust a model's advertised accuracy; test it on *your* data.

### 2. A library changed its API
The original plan used `mediapipe.solutions.face_detection`, which most tutorials show. The installed MediaPipe
version had **removed** that API. The code silently fell back to the weaker Haar detector. It was only caught
because the detector prints which backend it is using.
Fix: switched to the newer **MediaPipe Tasks API**, which needs a model file, downloaded automatically.
**Lesson:** tutorials go out of date; read the current docs, and make silent fallbacks visible.

### 3. Small faces were missed
MediaPipe's short-range model missed a small, distant face (a footballer, ~30 pixels wide) in a test image. The
first backup, the Haar cascade, then made it worse: it boxed the player's chest instead of his face (a false
positive). Fix: replace Haar with **YuNet**, a small CNN detector in OpenCV, which found the real face with 92%
confidence. The app also labels faces under 64 pixels as "less reliable", since a 30-pixel face scaled up to
224x224 has almost no detail left for the classifier.
**Lesson:** look at the boxes, not just the count. "1 face found" can still be the wrong thing.

### 4. Avoiding fooling ourselves (leakage)
Frames of one video are near-duplicates, so a normal random split would give inflated scores. Fix: `GroupKFold` by
video, plus a test set that's excluded from training at download time (Part 5).

### 5. Video reading is messier than it looks
- Some videos report a wrong or zero frame count. Fix: count frames manually if needed.
- Jumping to a frame number (`CAP_PROP_POS_FRAMES`) is inaccurate for many codecs. Fix: read in order with
  `grab()` / `retrieve()`.
- Some frames have no face. Fix: ignore those frames in the average, but fall back to the whole frame if no frame has a face.

### 6. Running on a laptop without a GPU
Embedding ~7,700 face crops on a CPU takes about 20 minutes. Fixes: batch processing, `torch.inference_mode()`,
CPU-only PyTorch (a much smaller install), and choosing a **linear probe** instead of full fine-tuning.

---

## Part 8: Interview questions with answers

### About the project
**Q: Explain your project in 30 seconds.**
A: A web app that detects deepfakes in images and short videos. It samples frames, finds faces with MediaPipe, crops
them, and scores each crop with a Vision Transformer from HuggingFace. Off-the-shelf models were at chance on the DFDC
benchmark, so I trained a linear probe on 1,200 DFDC videos, which reached 89% accuracy and 0.95 ROC-AUC on 100
held-out videos. It's deployed with Streamlit.

**Q: Why crop faces instead of using the whole frame?**
A: Manipulation happens on the face; the background is noise. The models were trained on face crops, so whole frames
are out of distribution. And cropping a 1080p frame down to 224x224 around the face keeps far more facial detail than
shrinking the whole frame.

**Q: Why add a margin around the face?**
A: Face-swap artifacts often sit at the blending boundary (jaw, hairline). A tight crop cuts them off.

**Q: How do you combine scores across faces and frames?**
A: Image: max over faces, since one fake face is enough. Video: mean over frames, which smooths per-frame noise.
Max is more sensitive but gives more false alarms; top-k mean is a middle ground for partially edited videos.

**Q: Why ignore frames without faces?**
A: Without a face, the model classifies background, which says nothing about manipulation and adds noise.

**Q: What was the hardest part?**
A: The pre-trained models scoring at chance on real data, and proving it wasn't my bug (Part 7, story 1).

**Q: Why a linear probe instead of fine-tuning?**
A: It runs on a CPU in minutes, has few parameters (so it overfits less with ~1,000 videos), and is easy to explain.
Full fine-tuning would likely do better but needs a GPU and more careful training.

**Q: How did you choose the regularisation strength C?**
A: 5-fold cross-validation grouped by video, trying 5 values from 0.003 to 0.3, picking the best ROC-AUC. All values
between 0.01 and 0.3 scored within about 0.002 AUC of each other, so the result isn't sensitive to the choice.

**Q: What's the UNCERTAIN band for?**
A: Scores near 0.5 mean the model can't tell. Saying "uncertain" there is more honest and safer than a coin-flip verdict.

### About ML concepts
**Q: What's the difference between precision and recall? Which matters more here?**
A: Precision = when I say fake, am I right? Recall = what share of fakes do I catch? For a public tool that might
accuse real people, false positives are very costly, so I'd favour precision and a low false-positive rate. For a
platform pre-screening content for human review, recall matters more.

**Q: Why is ROC-AUC useful?**
A: It measures ranking quality across *all* thresholds, so it doesn't depend on picking 0.5. It's also unaffected by
class balance.

**Q: What's overfitting and how did you prevent it?**
A: Memorising the training data instead of learning general patterns. Prevented with L2 regularisation, a simple
model (a linear probe), cross-validation, and a separate test set never used during training or tuning.

**Q: What is data leakage? Give an example from your project.**
A: Test information leaking into training. Example: frames from the same video in both train and validation. Fixed
with `GroupKFold`. A remaining leak is that the same DFDC actors appear in real and fake videos.

**Q: What is transfer learning?**
A: Reusing a model trained on one task as a starting point for another, so you need far less data and compute.

**Q: CNN vs Vision Transformer?**
A: A CNN uses local filters and builds up from edges to objects; it has a built-in bias toward locality. A ViT splits
the image into patches and uses attention so any patch can relate to any other from the first layer. ViTs need more
data to train from scratch, but transfer very well when pre-trained.

**Q: What does softmax do?**
A: It turns raw scores (logits) into probabilities that are positive and sum to 1.

**Q: Are the model's probabilities trustworthy as real probabilities?**
A: Not necessarily. Neural networks are often **miscalibrated** (overconfident). 0.9 doesn't mean "90% of such cases
are fake". Calibration methods like temperature scaling or Platt scaling fix this; I didn't apply them, which is a limitation.

**Q: Your cross-validation said 84% but the test said 89%. Why?**
A: Noise. With 100 test videos, the 95% range is about +/-6%, and both numbers fall within each other's ranges.

**Q: What is domain shift?**
A: When the data a model sees in use differs from its training data (compression, resolution, lighting, generator
type). It is the main reason deepfake detectors fail in the real world.

### About engineering
**Q: Why cache the model in Streamlit?**
A: Streamlit reruns the whole script on every interaction. Without `st.cache_resource`, every click would reload a
340 MB model.

**Q: Why batch inference?**
A: The GPU or CPU processes 16 images in one forward pass much faster than 16 separate passes.

**Q: Why `torch.inference_mode()`?**
A: It turns off gradient tracking, which saves memory and time when we're only predicting.

**Q: How would you deploy and scale this?**
A: Now: Streamlit Cloud or a HuggingFace Space (Docker), CPU-only. To scale: separate a FastAPI inference service from
the UI, use a GPU, add a job queue for videos, and export the model to ONNX for faster CPU inference.

### Ethics and limits
**Q: Can this tool prove a video is fake?**
A: No. It gives evidence, not proof. New generators, compression, and filters can fool it. It should support human
review, never replace it.

**Q: How could an attacker beat your detector?**
A: Heavy compression or blur, generators it never saw, or adversarial noise designed to flip the prediction.
Detection is an arms race.

**Q: What would you improve next?**
A: (1) Full fine-tuning on a GPU. (2) A test set with *different people* and *different datasets* (Celeb-DF,
FaceForensics++). (3) Calibration. (4) Temporal models that look at motion between frames, not single frames.
(5) Grad-CAM heatmaps to show *where* on the face the model looked.

---

## Part 9: Exercises

Start easy, finish hard. Write down your results in the README.
1. **Run it:** `streamlit run app.py`. Upload a photo of yourself and an AI face (for example from
   thispersondoesnotexist.com). Record the scores.
2. **Margin experiment:** change the crop margin slider to 0 and 0.6. How do the scores change? Why?
3. **Aggregation experiment:** on a video, compare mean vs max vs top-25% mean.
4. **Threshold experiment:** in `reports/scores.csv`, find the threshold that gives a false-positive rate under 5%.
   What happens to recall?
5. **Frames experiment:** `python scripts/evaluate.py --frames 4` vs `--frames 16`. Is it worth the extra time?
6. **Robustness test:** JPEG-compress or blur the test images and re-run. How fast does accuracy drop?
7. **New dataset:** download a small Kaggle deepfake image set into `real/` and `fake/` folders and evaluate on it
   (`python scripts/evaluate.py --data data/kaggle`). Does the probe still work? (Probably worse. Why?)
8. **Add a feature:** a "Download results as CSV" button in the Video tab (`st.download_button`).
9. **Hard:** fully fine-tune the ViT on Google Colab's free GPU with the HuggingFace `Trainer`, and compare with the probe.
10. **Hard:** add Grad-CAM or attention maps to show which face regions drive the prediction.

---

## Part 10: Use this file with an AI tutor

Copy everything in the box below, paste it into an AI chat (ChatGPT, Claude, Gemini...), then paste this whole
`LEARN.md` file after it.

```
You are my patient tutor. I am a beginner with basic Python and no data-science background.
Below is a learning guide for a deepfake detection project I need to fully understand and explain
in an interview.

Teach me the guide ONE section at a time, in order (Part 1, then Part 2.1, 2.2, ...). For each section:
1. Explain it in simple words with an everyday analogy.
2. Show a tiny runnable Python example where it makes sense, and tell me what output to expect.
3. Ask me 2-3 questions to check I understood. Wait for my answers, correct my mistakes kindly,
   and only move on when I get them right or ask to continue.
4. Point me to the matching video link from the guide if I'm struggling.

When we reach Part 4 (the code), ask me to paste each file from the repository and walk me through it
line by line. When we reach Part 8 (interview questions), switch to mock-interview mode: ask me each
question, let me answer, then score my answer out of 10 and show a better version.

At the end, give me a 10-question final test covering the whole project.
Start now with Part 1.
```

Tips:
- Paste the actual code files from the repo when the tutor asks. It teaches much better with the real code.
- If something is confusing, say "explain it like I'm 12" or "give me another example".
- Do the exercises in Part 9 and paste your results to the tutor for feedback.

---

## Part 11: Glossary

| Term | Meaning |
|---|---|
| Aggregation | Combining many scores (per face or per frame) into one. |
| Batch | A group of inputs processed together in one forward pass. |
| BGR / RGB | Channel order of colour images. OpenCV uses BGR, everything else uses RGB. |
| Binary classification | Predicting one of two classes. |
| [CLS] token | Extra ViT token whose final vector summarises the whole image (768 numbers here). |
| Confusion matrix | 2x2 table of TN, FP, FN, TP. |
| Cross-validation | Splitting training data into k parts, training on k-1 and validating on 1, rotating k times. |
| DFDC | Deepfake Detection Challenge dataset (Meta, 2019-2020). |
| Domain shift | When real-world data differs from training data. |
| Embedding | A list of numbers describing an input, produced by a model. |
| Epoch | One full pass over the training data (used in fine-tuning). |
| False positive | A real face wrongly called fake. |
| fps | Frames per second. |
| GroupKFold | Cross-validation that keeps all items of a group (here, a video) in the same fold. |
| HuggingFace Hub | Website hosting pre-trained models and datasets. |
| Inference | Using a trained model to predict (as opposed to training it). |
| Leakage | Test information leaking into training, inflating scores. |
| Linear probe | A simple linear classifier trained on top of a frozen model's embeddings. |
| Logits | Raw model outputs before softmax. |
| Logistic regression | Linear model + sigmoid, giving a probability for 2 classes. |
| MediaPipe | Google's library for on-device vision tasks like face detection. |
| Overfitting | Memorising training data, so the model does badly on new data. |
| Pre-trained model | A model already trained by someone else, reused here. |
| Regularisation | Penalising model complexity to reduce overfitting (C in scikit-learn). |
| ROC-AUC | Threshold-independent ranking quality; 0.5 = random, 1.0 = perfect. |
| Softmax | Turns logits into probabilities that sum to 1. |
| Streamlit | Python library for building web apps without HTML or JavaScript. |
| Tensor | Multi-dimensional array (PyTorch's version of numpy arrays). |
| Threshold | Cut-off that turns a probability into a decision. |
| Transfer learning | Reusing a pre-trained model for a new task. |
| ViT | Vision Transformer: splits images into patches and uses attention. |

---

## Part 12: All resources

**Videos**
| Topic | Link |
|---|---|
| Python for beginners | [freeCodeCamp: Learn Python - Full Course](https://www.youtube.com/watch?v=rfscVS0vtbw) |
| OpenCV | [freeCodeCamp: OpenCV Course with Python](https://www.youtube.com/watch?v=oXlwWbU8l2o) |
| PyTorch | [freeCodeCamp: PyTorch for Deep Learning](https://www.youtube.com/watch?v=V_xro1bcAuA) |
| Neural networks | [3Blue1Brown playlist](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi): [Ch.1](https://www.youtube.com/watch?v=aircAruvnKk), [Ch.2](https://www.youtube.com/watch?v=IHZwWFHWa-w), [Ch.3](https://www.youtube.com/watch?v=Ilg3gGewQ5U) |
| Convolutions / CNNs | [3Blue1Brown: But what is a convolution?](https://www.youtube.com/watch?v=KuXjwB4LzSA) |
| Transformers and attention | [3Blue1Brown Ch.5](https://www.youtube.com/watch?v=wjZofJX0v4M), [Ch.6](https://www.youtube.com/watch?v=eMlx5fFNoYc) |
| Vision Transformer paper | [Yannic Kilcher: An Image is Worth 16x16 Words](https://www.youtube.com/watch?v=TrdevFK_am4) |
| Logistic regression | [StatQuest](https://www.youtube.com/watch?v=yIYKR4sgzI8) |
| Confusion matrix | [StatQuest](https://www.youtube.com/watch?v=Kdsp6soqA7o) |
| Sensitivity / specificity | [StatQuest](https://www.youtube.com/watch?v=vP06aMoz4v8) |
| ROC and AUC | [StatQuest](https://www.youtube.com/watch?v=4jRBRDbJemM) |
| Cross-validation | [StatQuest](https://www.youtube.com/watch?v=fSytzGwwBVw) |
| Bias / variance (overfitting) | [StatQuest](https://www.youtube.com/watch?v=EuBBz3bI-aA) |
| Regularisation | [StatQuest: Ridge (L2)](https://www.youtube.com/watch?v=Q81RR3yKn30) |
| Deeper (optional) | [Andrej Karpathy: Neural Networks Zero to Hero](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) |

**Docs**
- [PyTorch 60-Minute Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html)
- [HuggingFace: image classification](https://huggingface.co/docs/transformers/tasks/image_classification)
- [MediaPipe Face Detector for Python](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector/python)
- [Streamlit: Get started](https://docs.streamlit.io/get-started)
- [scikit-learn: model evaluation](https://scikit-learn.org/stable/modules/model_evaluation.html)

**Papers (for the curious)**
- ViT: Dosovitskiy et al., 2020, [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
- DFDC: Dolhansky et al., 2020, [arXiv:2006.07397](https://arxiv.org/abs/2006.07397)
- FaceForensics++: Rössler et al., 2019, [arXiv:1901.08971](https://arxiv.org/abs/1901.08971)

**Models and data used**
- [prithivMLmods/Deep-Fake-Detector-v2-Model](https://huggingface.co/prithivMLmods/Deep-Fake-Detector-v2-Model)
- [dima806/deepfake_vs_real_image_detection](https://huggingface.co/dima806/deepfake_vs_real_image_detection)
- [dfb-data/deep-fake-detection-cropped](https://huggingface.co/datasets/dfb-data/deep-fake-detection-cropped) (DFDC mirror; check the original DFDC terms before redistributing)
