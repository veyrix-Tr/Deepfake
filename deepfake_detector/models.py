"""Pre-trained deepfake face classifiers from the HuggingFace Hub.

Every model is wrapped so it exposes one thing: ``predict_proba(images) -> P(fake)``.
Different models use different label names ("Fake", "Deepfake", "Realism", ...), so we
map labels to fake/real by keyword and sum the probabilities of all "fake" labels.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from PIL import Image

# Display name -> HuggingFace model id. Both are ViT image classifiers fine-tuned on
# real vs. deepfake face crops. Add your own fine-tuned model here.
MODEL_REGISTRY: dict[str, str] = {
    "Pre-trained: ViT Deepfake Detector v2 (prithivMLmods)": "prithivMLmods/Deep-Fake-Detector-v2-Model",
    "Pre-trained: ViT Deepfake vs Real (dima806)": "dima806/deepfake_vs_real_image_detection",
}
DEFAULT_MODEL = next(iter(MODEL_REGISTRY))

FAKE_KEYWORDS = ("fake", "deepfake", "manipulat", "synthetic", "generated", "artificial", "spoof")
REAL_KEYWORDS = ("real", "authentic", "genuine", "original", "human", "pristine")


def resolve_fake_indices(id2label: dict, fake_labels: Iterable[str] | None = None) -> list[int]:
    """Return the class indices that mean 'fake'."""
    labels = {int(i): str(l) for i, l in id2label.items()}
    if fake_labels is not None:
        wanted = {l.lower() for l in fake_labels}
        idx = [i for i, l in labels.items() if l.lower() in wanted]
    else:
        idx = [i for i, l in labels.items() if any(k in l.lower() for k in FAKE_KEYWORDS)]
        if not idx:  # e.g. labels {"real", "ai"} - fake = everything that is not "real"
            real = [i for i, l in labels.items() if any(k in l.lower() for k in REAL_KEYWORDS)]
            if real and len(real) < len(labels):
                idx = [i for i in labels if i not in real]
    if not idx:
        raise ValueError(f"Cannot tell which labels mean 'fake' in {labels}; pass fake_labels=[...]")
    return sorted(idx)


def _to_pil(img) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    return Image.fromarray(np.asarray(img, dtype=np.uint8)).convert("RGB")


class DeepfakeClassifier:
    def __init__(self, model_id: str, device: str | None = None,
                 fake_labels: Iterable[str] | None = None):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.torch = torch
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageClassification.from_pretrained(model_id).to(self.device).eval()
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.fake_indices = resolve_fake_indices(self.id2label, fake_labels)

    @property
    def labels(self) -> str:
        return ", ".join(f"{v}{' (fake)' if k in self.fake_indices else ''}" for k, v in self.id2label.items())

    def _forward(self, images: Sequence, batch_size: int, fn) -> np.ndarray:
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(images), batch_size):
                batch = [_to_pil(im) for im in images[i:i + batch_size]]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                out.append(fn(self.model(**inputs, output_hidden_states=True)).float().cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, images: Sequence, batch_size: int = 16) -> np.ndarray:
        """Return P(fake) for each image (numpy RGB arrays or PIL images)."""
        if len(images) == 0:
            return np.zeros(0, dtype=np.float32)
        return self._forward(images, batch_size,
                             lambda o: o.logits.softmax(dim=-1)[:, self.fake_indices].sum(dim=-1))

    def embed(self, images: Sequence, batch_size: int = 16) -> np.ndarray:
        """Return the ViT [CLS] embedding of each image (shape N x 768) - used by the linear probe."""
        return self._forward(images, batch_size, lambda o: o.hidden_states[-1][:, 0])


class ProbeClassifier:
    """Frozen ViT backbone + logistic regression trained on our own data (scripts/train_probe.py)."""

    def __init__(self, probe_path: str | Path, device: str | None = None):
        import joblib
        bundle = joblib.load(probe_path)
        self.backbone = DeepfakeClassifier(bundle["backbone"], device=device)
        self.clf = bundle["sklearn"]
        self.model_id = f"{bundle['backbone']} + linear probe ({Path(probe_path).name})"
        self.labels = "Real, Fake (fake)"

    def predict_proba(self, images: Sequence, batch_size: int = 16) -> np.ndarray:
        if len(images) == 0:
            return np.zeros(0, dtype=np.float32)
        return self.clf.predict_proba(self.backbone.embed(images, batch_size))[:, 1]


# Register the probe only once it has been trained.
PROBE_PATH = Path(__file__).resolve().parent.parent / "models" / "dfdc_probe.joblib"
OURS_NAME = "Ours: DFDC-tuned linear probe (trained in this project)"
if PROBE_PATH.exists():  # ours goes first: it is the default and the best model on our benchmark
    MODEL_REGISTRY = {OURS_NAME: f"probe:{PROBE_PATH}", **MODEL_REGISTRY}
DEFAULT_MODEL = next(iter(MODEL_REGISTRY))


def load_classifier(name_or_id: str = DEFAULT_MODEL, device: str | None = None):
    target = MODEL_REGISTRY.get(name_or_id, name_or_id)
    if target.startswith("probe:"):
        return ProbeClassifier(target[len("probe:"):], device=device)
    return DeepfakeClassifier(target, device=device)
