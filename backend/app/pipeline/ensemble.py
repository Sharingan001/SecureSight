"""Adaptive Ensemble Scorer — Calibrated weighted fusion + 5-tier verdict.

Runs all applicable pipelines in parallel via ThreadPoolExecutor,
aggregates via calibrated weighted average, maps to verdict.

The main AI model (see ai_ensemble.py) carries most of the weight because it was the
only pipeline that clearly told fakes from real photos on images outside the training
data. It rarely detects face swaps and is unreliable on videos, so two more detectors are not averaged
in: a suspicious face (face_swap.py) or video (ai_video.py) raises the final score on its own.
Re-measure on held-out images before changing the constants.

All model imports are wrapped in try/except so unavailable models are
skipped — but failed pipelines are EXCLUDED from scoring, not zero-scored.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import numpy as np

from app.config import settings
from app.pipeline.preprocessor import PreprocessResult

logger = logging.getLogger(__name__)

# One pool for the life of the process. Creating a pool per analysis leaked about 13
# threads each time, because PyTorch keeps helper threads for every thread that calls it.
_pool = ThreadPoolExecutor(max_workers=8)

# 16 total pipeline definitions. Not all run for every input:
# - Face-only pipelines skip when no face detected
# - Video-only pipelines skip for images
# - Xception skips when no trained weights available
PIPELINE_WEIGHTS = {
    "ai_ensemble": 3.0,     # main AI model on the full image: about 90% of the average for a photo
    "face_swap": 0.0,       # not averaged: it raises the final score, see the end of run_all_pipelines
    "ai_video": 0.0,        # videos only, and not averaged either
    "xception": 0.10,       # XceptionNet (face crops only)
    "frequency": 0.04,
    "temporal": 0.04,
    "biometric": 0.03,
    "audio": 0.04,
    "lipsync": 0.04,
    "ela": 0.05,
    "copy_move": 0.03,
    "jpeg_ghost": 0.03,
    "exif": 0.03,
    "eye_reflection": 0.03,
    "shadow": 0.02,
    "noise": 0.02,
}

PIPELINE_TIERS = {
    "ai_ensemble": 1, "face_swap": 1, "ai_video": 1, "xception": 1, "audio": 1, "lipsync": 1,
    "ela": 2, "copy_move": 2, "jpeg_ghost": 2, "exif": 2,
    "eye_reflection": 3, "shadow": 3, "noise": 3,
    "frequency": 4, "biometric": 4, "temporal": 4,
}


def _sigmoid_calibrate(score: float, steepness: float = 10.0, midpoint: float = 0.5) -> float:
    """Sigmoid calibration to sharpen probabilities."""
    return float(1.0 / (1.0 + np.exp(-steepness * (score - midpoint))))


def _calibrate_main(score: float, is_video: bool = False, video_checked: bool = False) -> float:
    """Spread the main model's score over the verdict bands.

    About 95% of real photos score below 0.04 and 1-3% score above 0.5. One model alone must
    not reach the two extreme verdicts: over half of all fakes also score near 0 (so never
    AUTHENTIC), and a few real photos score near 1 (so never CONFIRMED_FAKE).

    On videos it is far less reliable: 23% of 200 real clips of people talking scored above 0.5.
    So the AI-video detector decides there. Only if that one could not run (not video_checked) can
    this model make a video SUSPICIOUS, and it never calls one fake.
    """
    if is_video:
        return float(np.interp(score, [0.0, 0.9, 1.0], [0.2, 0.3, 0.3 if video_checked else 0.45]))
    return float(np.interp(score, [0.0, 0.04, 0.5, 0.9], [0.2, 0.4, 0.7, 0.8]))


def _map_verdict(score: float) -> str:
    """Map 0-100 score to 5-tier verdict."""
    if score < settings.THRESH_AUTHENTIC:
        return "AUTHENTIC"
    elif score < settings.THRESH_LIKELY_AUTH:
        return "LIKELY_AUTHENTIC"
    elif score < settings.THRESH_SUSPICIOUS:
        return "SUSPICIOUS"
    elif score < settings.THRESH_LIKELY_FAKE:
        return "LIKELY_FAKE"
    else:
        return "CONFIRMED_FAKE"


def _safe_import(module_path: str):
    """Safely import a pipeline module. Returns the predict function or None."""
    try:
        import importlib
        mod = importlib.import_module(module_path)
        return mod.predict
    except Exception as exc:
        logger.warning(f"Pipeline import failed for {module_path}: {exc}")
        return None


def _batch_face_predict(model_module) -> Any:
    """Return a wrapper that calls predict_batch() and averages scores across all faces.

    This ensures multi-face images/videos get full coverage rather than
    only scoring the primary (largest) detected face.
    """
    def _predict_all_faces(face_crops: list) -> dict:
        import time
        t0 = time.perf_counter()
        results = model_module.predict_batch(face_crops)
        if not results:
            return {"score": 0.0, "execution_ms": 0, "details": {"batch_faces": 0}}
        avg_score = sum(r["score"] for r in results) / len(results)
        max_score = max(r["score"] for r in results)
        # Use weighted combo: 60% max (catches worst face) + 40% avg (overall signal)
        combined = 0.6 * max_score + 0.4 * avg_score
        elapsed = int((time.perf_counter() - t0) * 1000)
        return {
            "score": combined,
            "execution_ms": elapsed,
            "details": {
                "batch_faces": len(results),
                "avg_score": avg_score,
                "max_score": max_score,
                "per_face": [r["score"] for r in results],
            },
        }
    return _predict_all_faces


def _median_frame(predict) -> Any:
    """Score up to 5 frames and keep the median, so one black or odd frame cannot decide."""
    def _predict_frames(frames: list) -> dict:
        picks = frames[::max(1, len(frames) // 5)][:5]
        results = sorted((predict(f) for f in picks), key=lambda r: r["score"])
        return results[len(results) // 2]
    return _predict_frames


def run_all_pipelines(preprocess: PreprocessResult, file_path: str) -> dict[str, Any]:
    """Execute all applicable pipelines in PARALLEL. Returns aggregated results.

    CRITICAL BEHAVIOR: Pipelines that crash are EXCLUDED from scoring,
    not zero-scored. A failed pipeline does not vote "authentic" — it
    simply doesn't vote at all. This prevents silent false negatives.
    """
    t0 = time.perf_counter()
    results: dict[str, dict] = {}
    failed_pipelines: list[str] = []

    # Determine which pipelines to run
    has_faces = len(preprocess.face_crops) > 0
    is_video = preprocess.media_type == "video"
    primary_face = preprocess.face_crops[0].image if has_faces else None
    all_face_images = [c.image for c in preprocess.face_crops]
    frames = preprocess.original_frames

    def _run_pipeline(name: str, fn, *args) -> tuple[str, dict, bool]:
        """Returns (name, result, success)."""
        try:
            result = fn(*args)
            # Pipelines report "could not analyze" as score 0.0 plus an error/status detail.
            # That is not evidence of authenticity, so it must not be scored.
            details = result.get("details", {})
            reason = details.get("error") or details.get("status")
            if reason:
                logger.warning(f"Pipeline '{name}' could not run: {reason}")
                return name, result, False
            return name, result, True
        except Exception as e:
            logger.error(f"Pipeline '{name}' crashed: {e}", exc_info=True)
            return name, {"score": 0.0, "execution_ms": 0, "details": {"error": str(e)}}, False

    # ── Build task list with safe imports ──────────────────────────────
    tasks = []

    # Tier 1A: Face-trained models — ONLY run on face crops
    if has_faces:
        fn = _safe_import("app.models.face_swap")
        if fn:
            tasks.append(("face_swap", fn, preprocess.face_crops))

        # Only run XceptionNet if it has TRAINED weights — random init is useless
        if settings.XCEPTION_WEIGHTS is not None:
            fn = _safe_import("app.models.xception")
            if fn:
                if len(all_face_images) > 1:
                    from app.models import xception as _xcp_mod
                    tasks.append(("xception", _batch_face_predict(_xcp_mod), all_face_images))
                else:
                    tasks.append(("xception", fn, primary_face))
        else:
            logger.debug("XceptionNet skipped: no trained weights configured (XCEPTION_WEIGHTS=None).")

        # Face-only forensics
        for name, mod_path in [
            ("frequency", "app.models.frequency"),
            ("eye_reflection", "app.models.eye_reflection"),
        ]:
            fn = _safe_import(mod_path)
            if fn:
                tasks.append((name, fn, primary_face))

        fn = _safe_import("app.models.biometric")
        if fn:
            tasks.append(("biometric", fn, all_face_images))

    # Tier 1B: AI Ensemble — runs on FULL image ALWAYS (even without faces)
    if frames:
        fn = _safe_import("app.models.ai_ensemble")
        if fn:
            tasks.append(("ai_ensemble", _median_frame(fn), frames))

    # Tier 2: Image forensics (always run on original frame)
    if frames:
        original = frames[0]
        for name, mod_path in [
            ("ela", "app.models.ela"),
            ("copy_move", "app.models.copy_move"),
            ("jpeg_ghost", "app.models.jpeg_ghost"),
            ("noise", "app.models.noise_analysis"),
        ]:
            fn = _safe_import(mod_path)
            if fn:
                tasks.append((name, fn, original))

        # Shadow needs original + optional face
        fn = _safe_import("app.models.shadow_lighting")
        if fn:
            tasks.append(("shadow", fn, original, primary_face))

    # EXIF (needs file path)
    fn = _safe_import("app.models.exif_analyzer")
    if fn:
        tasks.append(("exif", fn, file_path))

    # Tier 4: Video-only pipelines
    if is_video:
        fn = _safe_import("app.models.ai_video")
        if fn and frames:
            tasks.append(("ai_video", fn, frames))

        if has_faces:
            fn = _safe_import("app.models.temporal")
            if fn:
                tasks.append(("temporal", fn, all_face_images))

            fn = _safe_import("app.models.lipsync")
            if fn and preprocess.audio_path:
                tasks.append(("lipsync", fn, frames, preprocess.audio_path))

        fn = _safe_import("app.models.audio")
        if fn and preprocess.audio_path:
            tasks.append(("audio", fn, preprocess.audio_path))

    # ── Execute in parallel ──────────────────────────────────────────
    futures = [_pool.submit(_run_pipeline, name, fn, *args) for name, fn, *args in tasks]
    for future in as_completed(futures):
        name, result, success = future.result()
        if success:
            results[name] = result
        else:
            failed_pipelines.append(name)
            # CRITICAL: Do NOT add failed pipelines to results.
            # They must not participate in scoring.

    if "ai_ensemble" not in results:
        # Without the main detector the rest is close to guessing, so a verdict would mislead.
        raise RuntimeError(f"The main AI detector could not run, refusing to give a verdict. Failed: {failed_pipelines}")

    # ── Weighted ensemble (only successful pipelines) ────────────────
    weighted_sum = 0.0
    weight_total = 0.0
    pipeline_scores = []

    for name, result in results.items():
        raw_score = result.get("score", 0.0)
        weight = PIPELINE_WEIGHTS.get(name, 0.05)
        tier = PIPELINE_TIERS.get(name, 4)

        if name == "ai_ensemble":
            calibrated = _calibrate_main(raw_score, is_video, "ai_video" in results)
        elif name == "xception":
            calibrated = raw_score
        else:
            calibrated = _sigmoid_calibrate(raw_score)

        weighted_sum += calibrated * weight
        weight_total += weight

        pipeline_scores.append({
            "pipeline": name,
            "tier": tier,
            "score": raw_score,
            "confidence": 1.0,
            "execution_ms": result.get("execution_ms", 0),
            "details": result.get("details", {}),
        })

    # Final score (0-100)
    overall = min(max(weighted_sum / weight_total * 100.0, 0.0), 100.0)
    # The main model calls face swaps and most AI-made videos real, so averaging would hide them. A
    # suspicious face or video raises the score instead, but one model alone never reaches CONFIRMED_FAKE.
    suspicion = max(results.get(name, {}).get("score", 0.0) for name in ("face_swap", "ai_video"))
    if suspicion >= 0.35:
        overall = max(overall, min(suspicion, 0.8) * 100.0)
    verdict = _map_verdict(overall)

    total_ms = int((time.perf_counter() - t0) * 1000)

    # Log warnings for failed pipelines
    if failed_pipelines:
        logger.warning(
            f"Analysis completed with {len(failed_pipelines)} failed pipeline(s): {failed_pipelines}. "
            f"These were EXCLUDED from scoring (not zero-scored)."
        )

    return {
        "overall_score": overall,
        "verdict": verdict,
        "pipeline_scores": pipeline_scores,
        "total_execution_ms": total_ms,
        "results_raw": results,  # for heatmap generation
        "failed_pipelines": failed_pipelines,
    }
