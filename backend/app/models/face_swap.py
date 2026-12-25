"""Tier 1 — Face-swap detector, trained for SecureSight (see backend/training/face_swap).

It learned from real FairFace photos (CC BY 4.0) and fakes made from those same photos, so no deepfake dataset
with research-only terms is involved. Only the retrained numbers are in weights/face_swap_v1.safetensors.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from app.models.perception import SIZE, examine

_FRAMES = 10  # shortcut: a video gets the mean of 10 frames, so a swap shown only briefly can be missed
_FACES = 10   # largest faces in a photo, half as many per video frame: each takes over a second without a GPU

# The model's raw output -> score on the app's 0-1 scale. Measured on 400 test images: 5% of real
# photos lie above 0.726 (0.35 = SUSPICIOUS) and 2% above 1.621 (0.60 = LIKELY_FAKE).
_RAW, _SCORE = [-4.0, 0.726, 1.621, 4.0], [0.0, 0.35, 0.60, 0.95]
# The mean over a video is lower. On 159 real clips 5% lie above -0.25 and 2% above 0.4.
_RAW_VIDEO = [-4.0, -0.25, 0.4, 4.0]


def _examine(face: np.ndarray) -> float:
    """Raw output for one upright BGR face: higher is more suspicious."""
    how = cv2.INTER_AREA if len(face) > SIZE else cv2.INTER_CUBIC
    return examine("face_swap_v1", [cv2.resize(face, (SIZE, SIZE), interpolation=how)])


def predict(face_crops: list) -> dict:
    """Score FaceCrops: the most suspicious face of a frame, and for a video the mean over frames."""
    t0 = time.perf_counter()
    frames: dict[int, list[np.ndarray]] = {}
    for crop in face_crops:
        if crop.aligned is not None:
            frames.setdefault(crop.frame_index, []).append(crop.aligned)
    if not frames:
        return {"score": 0.0, "execution_ms": 0, "details": {"error": "No face with visible eyes, nose and mouth"}}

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
