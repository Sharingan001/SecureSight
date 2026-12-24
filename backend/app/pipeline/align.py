"""Turn a face upright. The face-swap detector is trained on, and scores, exactly this crop."""

from __future__ import annotations

import cv2
import numpy as np

# Where the eyes, nose and mouth corners end up in the crop (which keeps 1.3x context)
LANDMARKS = (np.array([[.34, .46], [.66, .46], [.5, .64], [.37, .82], [.63, .82]], np.float32) + .15) / 1.3


def align_face(img: np.ndarray, landmarks: np.ndarray) -> np.ndarray | None:
    """Square upright crop at the face's own resolution. landmarks: MTCNN's 5 points (x, y)."""
    landmarks = np.asarray(landmarks, np.float32)
    pairs = np.triu_indices(5, 1)

    def distances(points):
        return np.linalg.norm(points[:, None] - points[None], axis=-1)[pairs]

    size = int(round(float(np.mean(distances(landmarks) / distances(LANDMARKS)))))
    matrix = cv2.estimateAffinePartial2D(landmarks, LANDMARKS * size, method=cv2.LMEDS)[0]
    return None if matrix is None else cv2.warpAffine(img, matrix, (size, size), flags=cv2.INTER_LINEAR)
