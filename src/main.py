"""Main pipeline orchestrator for the ANPR system.

Owns the Confirmation_Buffer (counts + confirmed) and wires together
detect → align → OCR → validate → confirm → save.
"""

import logging
import sys

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper

import cv2
import numpy as np

from src.detect import detect_plates
from src.align import align_plate
from src.ocr import extract_text
from src.validate import is_valid_plate
from src.storage import save_plate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Confirmation_Buffer — module-level state
# ---------------------------------------------------------------------------
counts: dict[str, int] = {}
confirmed: set[str] = set()


def process_plate(plate_text: str) -> bool:
    """Process a validated plate text through the Confirmation_Buffer.

    Returns True if this observation newly confirms the plate (3rd sighting).
    Once confirmed, further calls are no-ops and return False.
    """
    if plate_text in confirmed:
        return False

    counts[plate_text] = counts.get(plate_text, 0) + 1

    if counts[plate_text] >= 3:
        confirmed.add(plate_text)
        save_plate(plate_text)
        return True

    return False


def reset_buffer() -> None:
    """Clear the Confirmation_Buffer. Useful for testing."""
    counts.clear()
    confirmed.clear()


def main() -> None:
    """Main pipeline loop: webcam → detect → align → OCR → validate → confirm → save → display."""
    logging.basicConfig(level=logging.INFO)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("Failed to open webcam")
        sys.exit(1)

    last_confirmed = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame from webcam")
            continue

        display = frame.copy()

        try:
            candidates = detect_plates(frame)
        except Exception:
            logger.exception("detect module error")
            continue

        for candidate in candidates:
            bbox = candidate["bbox"]
            roi = candidate["roi"]

            try:
                aligned = align_plate(roi)
            except Exception:
                logger.exception("align module error")
                aligned = roi

            try:
                text = extract_text(aligned)
            except Exception:
                logger.exception("ocr module error")
                text = ""

            logger.info("Raw OCR output: %r", text)

            try:
                valid = is_valid_plate(text)
            except Exception:
                logger.exception("validate module error")
                valid = False

            if valid:
                logger.info("Validated plate: %s", text)
                newly_confirmed = process_plate(text)
                if newly_confirmed:
                    last_confirmed = text
                    logger.info("Confirmed plate: %s", text)

            x, y, w, h = bbox
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Aligned Plate", aligned)

        if last_confirmed:
            cv2.putText(display, last_confirmed, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("ANPR System", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
