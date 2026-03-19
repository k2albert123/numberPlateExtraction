"""
OCR Engine — extracts text from a rectified plate image using Tesseract.
"""

import logging

import cv2
import numpy as np
import pytesseract

logger = logging.getLogger(__name__)

_DEFAULTS = {
    "blur_kernel": 3,
    "block_size": 11,
    "threshold_c": 2,
}

_TESSERACT_CONFIG = (
    "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
)


def extract_text(image: np.ndarray, config: dict | None = None) -> str:
    """
    Preprocesses image and runs Tesseract.

    config keys (all optional, with defaults):
      blur_kernel:   int  = 3
      block_size:    int  = 11
      threshold_c:   int  = 2

    Returns uppercase stripped string, or '' on error.
    """
    cfg = {**_DEFAULTS, **(config or {})}

    blur_kernel: int = cfg["blur_kernel"]
    block_size: int = cfg["block_size"]
    threshold_c: int = cfg["threshold_c"]

    # 1. Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # 2. Adaptive threshold
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        threshold_c,
    )

    # 3. Median blur
    blurred = cv2.medianBlur(binary, blur_kernel)

    # 4. Tesseract OCR
    try:
        raw = pytesseract.image_to_string(blurred, config=_TESSERACT_CONFIG)
    except pytesseract.TesseractError as exc:
        logger.error("Tesseract error during OCR: %s", exc)
        return ""

    # 5. Strip and uppercase
    return raw.strip().upper()
