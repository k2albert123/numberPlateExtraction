"""
src/detect.py — Plate Detector

Exposes a single public function:
    detect_plates(frame: np.ndarray) -> list[dict]
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Detection filter constants
_MIN_ASPECT_RATIO = 2.0
_MAX_ASPECT_RATIO = 5.0
_MIN_AREA = 1000


def detect_plates(frame: np.ndarray) -> list[dict]:
    """
    Returns a list of candidate dicts, each with:
      'bbox': (x, y, w, h)
      'roi':  np.ndarray  — cropped plate region
    Returns [] when no candidates are found.
    """
    if frame is None or frame.size == 0:
        logger.warning("detect_plates received an empty or None frame")
        return []

    try:
        # Step 1: Grayscale
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame.copy()

        # Step 2: Bilateral filter — reduces noise while preserving edges
        filtered = cv2.bilateralFilter(gray, d=11, sigmaColor=17, sigmaSpace=17)

        # Step 3: Canny edge detection
        edges = cv2.Canny(filtered, threshold1=30, threshold2=200)

        # Step 4: Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for contour in contours:
            # Approximate contour to a polygon
            perimeter = cv2.arcLength(contour, closed=True)
            approx = cv2.approxPolyDP(contour, epsilon=0.018 * perimeter, closed=True)

            # We look for roughly rectangular shapes (4 vertices)
            if len(approx) < 4:
                continue

            x, y, w, h = cv2.boundingRect(approx)

            # Avoid division by zero
            if h == 0:
                continue

            area = w * h
            aspect_ratio = w / h

            # Step 5: Filter by aspect ratio and area
            if not (_MIN_ASPECT_RATIO <= aspect_ratio <= _MAX_ASPECT_RATIO):
                continue
            if area < _MIN_AREA:
                continue

            roi = frame[y : y + h, x : x + w]
            candidates.append({"bbox": (x, y, w, h), "roi": roi})

        return candidates

    except Exception:
        logger.exception("Unexpected error in detect_plates")
        return []
