"""Explainability Engine — flagged face, ELA and copy-move overlays."""

from __future__ import annotations

import os
import uuid

import cv2
import numpy as np

from app.config import settings


def generate_ela_overlay(original: np.ndarray, ela_map: np.ndarray) -> np.ndarray:
    """Create ELA visualization overlay on original image."""
    ela_color = cv2.applyColorMap(ela_map, cv2.COLORMAP_HOT)
    ela_resized = cv2.resize(ela_color, (original.shape[1], original.shape[0]))
    overlay = cv2.addWeighted(original, 0.6, ela_resized, 0.4, 0)
    return overlay


def save_heatmap(image: np.ndarray, analysis_id: str, heatmap_type: str) -> str:
    """Save heatmap image to output directory. Returns file path."""
    output_dir = settings.OUTPUT_DIR / analysis_id
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{heatmap_type}_{uuid.uuid4().hex[:8]}.png"
    filepath = str(output_dir / filename)
    cv2.imwrite(filepath, image)
    return filepath


def generate_all_visuals(
    analysis_id: str,
    original: np.ndarray,
    results_raw: dict,
) -> list[dict]:
    """Generate all explainability visualizations. Returns list of {type, path}."""
    visuals = []

    # Which face looked swapped. No heatmap: on real face swaps it often pointed beside the changed area.
    swap = results_raw.get("face_swap", {})
    if swap.get("score", 0.0) >= 0.35:
        visuals.append({"type": "flagged_face", "path": save_heatmap(swap["face"], analysis_id, "flagged_face")})

    # ELA overlay
    if "ela" in results_raw:
        ela_details = results_raw["ela"].get("details", {})
        ela_map_data = ela_details.get("ela_map") if isinstance(ela_details, dict) else None
        if ela_map_data is None:
            ela_map_data = results_raw["ela"].get("ela_map")
        if ela_map_data is not None:
            try:
                ela_overlay = generate_ela_overlay(original, ela_map_data)
                path = save_heatmap(ela_overlay, analysis_id, "ela_overlay")
                visuals.append({"type": "ela", "path": path})
            except Exception:
                pass

    # Copy-move overlay
    if "copy_move" in results_raw:
        cm_details = results_raw["copy_move"].get("details", {})
        mask_data = cm_details.get("overlay_mask") if isinstance(cm_details, dict) else None
        if mask_data is None:
            mask_data = results_raw["copy_move"].get("overlay_mask")
        if mask_data is not None:
            try:
                mask_color = cv2.applyColorMap(mask_data, cv2.COLORMAP_AUTUMN)
                mask_resized = cv2.resize(mask_color, (original.shape[1], original.shape[0]))
                overlay = cv2.addWeighted(original, 0.7, mask_resized, 0.3, 0)
                path = save_heatmap(overlay, analysis_id, "copy_move_overlay")
                visuals.append({"type": "copy_move", "path": path})
            except Exception:
                pass

    return visuals
