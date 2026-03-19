"""
align.py — Plate Aligner module for the ANPR pipeline.

Applies a 4-point perspective transform to a detected plate ROI,
producing a rectified plate image suitable for OCR.
"""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


def order_points(pts: np.ndarray) -> np.ndarray:
    """
    Order four 2-D points as: top-left, top-right, bottom-right, bottom-left.

    Parameters
    ----------
    pts : np.ndarray, shape (4, 2)
        Four (x, y) corner points in any order.

    Returns
    -------
    np.ndarray, shape (4, 2)
        Points reordered as [top-left, top-right, bottom-right, bottom-left].
    """
    pts = np.array(pts, dtype="float32")
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)          # x + y
    diff = pts[:, 1] - pts[:, 0]  # y - x

    # Top-left: smallest sum; tiebreak by smallest diff.
    # Bottom-right: largest sum; tiebreak by largest diff.
    # Use lexsort (secondary key first): sort by (diff, s) for sum-based picks.
    order_by_sum = np.lexsort((diff, s))
    rect[0] = pts[order_by_sum[0]]   # top-left  (smallest sum, then smallest diff)
    rect[2] = pts[order_by_sum[-1]]  # bottom-right (largest sum, then largest diff)

    # Top-right: smallest diff; tiebreak by smallest sum.
    # Bottom-left: largest diff; tiebreak by largest sum.
    order_by_diff = np.lexsort((s, diff))
    rect[1] = pts[order_by_diff[0]]   # top-right  (smallest diff, then smallest sum)
    rect[3] = pts[order_by_diff[-1]]  # bottom-left (largest diff, then largest sum)

    return rect


def align_plate(roi: np.ndarray) -> np.ndarray:
    """
    Apply a 4-point perspective transform to roi.

    Falls back to the original roi (resized to at least 100 × 30) if corners
    cannot be determined.

    Parameters
    ----------
    roi : np.ndarray
        Cropped BGR (or grayscale) plate region from the detector.

    Returns
    -------
    np.ndarray
        Rectified plate image with dimensions ≥ 100 × 30 pixels.
    """
    min_w, min_h = 100, 30

    def _ensure_min_size(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        new_w = max(w, min_w)
        new_h = max(h, min_h)
        if new_w != w or new_h != h:
            img = cv2.resize(img, (new_w, new_h))
        return img

    try:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi.copy()
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return _ensure_min_size(roi)

        # Use the largest contour.
        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

        if len(approx) != 4:
            return _ensure_min_size(roi)

        corners = order_points(approx.reshape(4, 2))
        tl, tr, br, bl = corners

        # Output width = max of top-edge and bottom-edge distances.
        width_top = np.linalg.norm(tr - tl)
        width_bot = np.linalg.norm(br - bl)
        out_w = max(int(max(width_top, width_bot)), min_w)

        # Output height = max of left-edge and right-edge distances.
        height_left = np.linalg.norm(bl - tl)
        height_right = np.linalg.norm(br - tr)
        out_h = max(int(max(height_left, height_right)), min_h)

        dst = np.array(
            [[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]],
            dtype="float32",
        )

        M = cv2.getPerspectiveTransform(corners, dst)
        warped = cv2.warpPerspective(roi, M, (out_w, out_h))
        return warped

    except Exception:
        logger.exception("align_plate: perspective transform failed, returning original ROI")
        return _ensure_min_size(roi)
