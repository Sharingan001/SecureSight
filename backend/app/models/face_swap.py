"""Tier 1 — Face-swap detector, trained for SecureSight (see backend/training/face_swap).

Meta's Perception Encoder (Apache 2.0) with retrained LayerNorms and a new last layer. It learned
from real FairFace photos (CC BY 4.0) and fakes made from those same photos, so no deepfake dataset
with research-only terms is involved. Only the retrained numbers are in weights/face_swap_v1.safetensors.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# The retrained numbers only fit this exact version of the base model.
_BASE = "timm/vit_pe_core_large_patch14_336.fb@e63206c8e3a0e9b699e40f31080eebd78fd2258e"
_WEIGHTS = Path(__file__).resolve().parents[2] / "weights" / "face_swap_v1.safetensors"
_SIZE = 336
_FRAMES = 10  # shortcut: a video gets the mean of 10 frames, so a swap shown only briefly can be missed
_FACES = 10   # largest faces in a photo, half as many per video frame: each takes over a second without a GPU

# The model's raw output -> score on the app's 0-1 scale. Measured on 400 test images: 5% of real
# photos lie above 0.726 (0.35 = SUSPICIOUS) and 2% above 1.621 (0.60 = LIKELY_FAKE).
_RAW, _SCORE = [-4.0, 0.726, 1.621, 4.0], [0.0, 0.35, 0.60, 0.95]
# The mean over a video is lower. On 159 real clips 5% lie above -0.25 and 2% above 0.4.
_RAW_VIDEO = [-4.0, -0.25, 0.4, 4.0]

_model = None


def _load_model():
    """Load (body, head) once. A failed load is tried again on the next analysis."""
    global _model
    if _model is None:
        import timm
        import torch
        from safetensors.torch import load_file
        try:
            trained = load_file(_WEIGHTS)
            body = timm.create_model("vit_pe_core_large_patch14_336.fb", pretrained=True, num_classes=0,
                                     pretrained_cfg_overlay={"hf_hub_id": _BASE})
            head = torch.nn.Linear(body.num_features, 2)
            head.load_state_dict({k[5:]: v for k, v in trained.items() if k.startswith("head.")})
            unknown = body.load_state_dict({k[5:]: v for k, v in trained.items() if k.startswith("body.")},
                                           strict=False).unexpected_keys
            if unknown:
                raise RuntimeError(f"weights do not fit the base model: {unknown[:3]}")
            if settings.resolved_device == "cuda":  # as in training: half precision except the LayerNorms
                body.to(torch.bfloat16)
                for module in body.modules():
                    if isinstance(module, torch.nn.LayerNorm):
                        module.float()
            for part in (body, head):
                part.requires_grad_(False).eval().to(settings.resolved_device)
            _model = body, head
        except Exception as e:
            logger.error(f"Could not load the face-swap detector: {e}")
    return _model


def _examine(face: np.ndarray) -> float:
    """Raw output for one upright BGR face: higher is more suspicious."""
    import torch
    body, head = _model
    device = settings.resolved_device
    x = cv2.resize(face, (_SIZE, _SIZE), interpolation=cv2.INTER_AREA if len(face) > _SIZE else cv2.INTER_CUBIC)
    x = torch.from_numpy(x[..., ::-1].copy()).permute(2, 0, 1)[None].to(device).float() / 127.5 - 1
    with torch.inference_mode(), torch.autocast(device, torch.bfloat16, enabled=device == "cuda"):
        out = head(torch.nn.functional.normalize(body(x), dim=1) * 16)[0].float()
    return (out[1] - out[0]).item()


def predict(face_crops: list) -> dict:
    """Score FaceCrops: the most suspicious face of a frame, and for a video the mean over frames."""
    t0 = time.perf_counter()
    frames: dict[int, list[np.ndarray]] = {}
    for crop in face_crops:
        if crop.aligned is not None:
            frames.setdefault(crop.frame_index, []).append(crop.aligned)
    if not frames:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "No face with visible eyes, nose and mouth"}}
    if _load_model() is None:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "Face-swap model not loaded"}}

    is_video = len(frames) > 1
    spread = np.linspace(0, len(frames) - 1, min(_FRAMES, len(frames))).round().astype(int)
    picks = [list(frames)[i] for i in spread]
    worst, checked = [], 0
    for index in picks:
        faces = sorted(frames[index], key=len, reverse=True)[:_FACES // 2 if is_video else _FACES]
        checked += len(faces)
        worst.append(max(((_examine(face), face) for face in faces), key=lambda r: r[0]))
    raw = float(np.mean([r[0] for r in worst]))
    face = max(worst, key=lambda r: r[0])[1]

    return {
        "score": float(np.interp(raw, _RAW_VIDEO if is_video else _RAW, _SCORE)),
        "execution_ms": int((time.perf_counter() - t0) * 1000),
        "details": {"raw": round(raw, 3), "faces_checked": checked, "frames_checked": len(picks)},
        "face": face,
    }
