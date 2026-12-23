"""
SecureSight — AI Image Detector

The score comes from haywoodsloan/ai-image-detector-dev-deploy alone. On images
the project was not trained on, it flagged 1-3% of real photos, while the other two flagged
25-31% and added nothing useful when combined with it. Those two are still run, but only
shown as supporting votes:
  - umm-maybe/AI-image-detector
  - Ateeqq/ai-vs-human-image-detector
"""

from __future__ import annotations

import time
import cv2
import numpy as np
from PIL import Image

_MAIN_MODEL = "haywoodsloan"
_models: dict = {}
_model_configs = {
    "haywoodsloan": {
        "repo": "haywoodsloan/ai-image-detector-dev-deploy",
        "fake_label": "artificial",
        "real_label": "real",
    },
    "umm_maybe": {
        "repo": "umm-maybe/AI-image-detector",
        "fake_label": "artificial",
        "real_label": "human",
    },
    "ateeqq": {
        "repo": "Ateeqq/ai-vs-human-image-detector",
        "fake_label": "ai",
        "real_label": "hum",
    },
}


def _get_device() -> int:
    """Return torch device index: 0 for CUDA GPU, -1 for CPU."""
    try:
        import torch
        return 0 if torch.cuda.is_available() else -1
    except ImportError:
        return -1


def _load_models():
    """Load all 3 detection models. Retried until the main model is available."""
    if _MAIN_MODEL in _models:
        return _models

    from transformers import pipeline as hf_pipeline

    device = _get_device()
    device_label = "GPU" if device == 0 else "CPU"

    for name, cfg in _model_configs.items():
        if name in _models:
            continue
        try:
            pipe = hf_pipeline(
                "image-classification",
                model=cfg["repo"],
                device=device,
            )
            _models[name] = pipe
            print(f"[AI Ensemble] ✓ Loaded {name} on {device_label}: {cfg['repo']}")
        except Exception as e:
            print(f"[AI Ensemble] ✗ Failed {name}: {e}")

    return _models


def predict(image_input) -> dict:
    """
    Score an image with the main model; the other two only add supporting votes.

    Args:
        image_input: BGR numpy array (from cv2) or PIL Image

    Returns:
        dict with 'score' (0-1), 'execution_ms', 'details'
    """
    t0 = time.perf_counter()

    # Convert to PIL
    if isinstance(image_input, np.ndarray):
        rgb = cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
    elif isinstance(image_input, Image.Image):
        pil_img = image_input
    else:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "Invalid input"}}

    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")

    models = _load_models()
    if _MAIN_MODEL not in models:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "Main model not loaded"}}

    # ── Run each model ──────────────────────────────────────────────
    model_scores = {}
    model_details = {}

    for name, pipe in models.items():
        cfg = _model_configs[name]
        try:
            result = pipe(pil_img)
            scores = {r["label"]: r["score"] for r in result}
            fake_score = scores.get(cfg["fake_label"], 0.0)

            model_scores[name] = fake_score
            model_details[name] = {
                "ai_score": fake_score,
                "raw": scores,
            }
        except Exception as e:
            model_details[name] = {"error": str(e)}

    if _MAIN_MODEL not in model_scores:
        ms = int((time.perf_counter() - t0) * 1000)
        return {"score": 0.0, "execution_ms": ms, "details": {"error": "Main model failed"}}

    scores_list = list(model_scores.values())

    # Count votes
    ai_votes = sum(1 for s in scores_list if s > 0.60)
    real_votes = sum(1 for s in scores_list if s < 0.40)
    uncertain = sum(1 for s in scores_list if 0.40 <= s <= 0.60)

    ms = int((time.perf_counter() - t0) * 1000)

    return {
        "score": float(model_scores[_MAIN_MODEL]),
        "execution_ms": ms,
        "details": {
            "main_model": _MAIN_MODEL,
            "models": model_details,
            "voting": {
                "ai_votes": ai_votes,
                "real_votes": real_votes,
                "uncertain": uncertain,
                "total_models": len(model_scores),
            },
        },
    }
