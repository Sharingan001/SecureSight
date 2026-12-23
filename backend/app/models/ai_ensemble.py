"""
SecureSight — Main AI Image Detector (haywoodsloan/ai-image-detector-dev-deploy)

On images the project was not trained on, it flagged 1-3% of real photos. Two more models,
umm-maybe and Ateeqq, used to run beside it: they flagged 25-31%, added nothing useful to the
score, and cost about 740 MB of memory per worker.
"""

from __future__ import annotations

import logging
import time

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_REPO = "haywoodsloan/ai-image-detector-dev-deploy"
_model = None


def _load_model():
    """Load the model once. A failed load is tried again on the next analysis."""
    global _model
    if _model is None:
        import torch
        from transformers import pipeline
        try:
            _model = pipeline("image-classification", model=_REPO, device=0 if torch.cuda.is_available() else -1)
        except Exception as e:
            logger.error(f"Could not load {_REPO}: {e}")
    return _model


def predict(image_input) -> dict:
    """Score a BGR numpy array or PIL image. 'score' is 0 (real) to 1 (AI-made)."""
    t0 = time.perf_counter()
    if isinstance(image_input, np.ndarray):
        image_input = Image.fromarray(cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB))

    model = _load_model()
    if model is None:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "Main model not loaded"}}

    scores = {r["label"]: r["score"] for r in model(image_input.convert("RGB"))}
    return {
        "score": float(scores["artificial"]),
        "execution_ms": int((time.perf_counter() - t0) * 1000),
        "details": {"main_model": _REPO, "raw": scores},
    }
