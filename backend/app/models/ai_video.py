"""Tier 1 — Detector of AI-made videos, trained for SecureSight.

It looks at whole frames, not at movement or sound. It learned from about 2,900 videos made by some 30 AI
tools (Rapidata, Apache 2.0) and from real pictures (SA-V by Meta and FairFace, CC BY 4.0, and Rapidata). Only the retrained
numbers are in weights/ai_video_v1.safetensors.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from app.models.perception import SIZE, examine

_FRAMES = 10  # shortcut: only 10 frames of a video are read, so a short AI-made part in a real one can be missed
_SHORT_SIDE = 448

# The model's raw output -> score on the app's 0-1 scale. Measured on 200 real clips of people talking,
# and 100 others as original and messenger copy: 5% lie above 0.66 (0.35 = SUSPICIOUS) and 2% above 1.37 (0.60 = LIKELY_FAKE).
_RAW, _SCORE = [-4.0, 0.66, 1.37, 4.0], [0.0, 0.35, 0.60, 0.95]


def _squares(frame: np.ndarray) -> list[np.ndarray]:
    """Three squares spread along the longer side: the crops the limits above were measured with."""
    k = _SHORT_SIDE / min(frame.shape[:2])
    if k != 1:
        size = [max(SIZE, round(side * k)) for side in (frame.shape[1], frame.shape[0])]
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    spare_y, spare_x = frame.shape[0] - SIZE, frame.shape[1] - SIZE
    wide = spare_x >= spare_y
    corners = [(spare_y // 2, int(spare_x * p)) if wide else (int(spare_y * p), spare_x // 2) for p in (.1, .5, .9)]
    return [frame[y:y + SIZE, x:x + SIZE] for y, x in corners]


def predict(frames: list[np.ndarray]) -> dict:
    """Score a video by the mean over frames spread through it."""
    t0 = time.perf_counter()
    picks = np.unique(np.linspace(0, len(frames) - 1, min(_FRAMES, len(frames))).round().astype(int))
    raw = float(np.mean([examine("ai_video_v1", _squares(frames[i])) for i in picks]))
    return {
        "score": float(np.interp(raw, _RAW, _SCORE)),
        "execution_ms": int((time.perf_counter() - t0) * 1000),
        "details": {"raw": round(raw, 3), "frames_checked": len(picks)},
    }
