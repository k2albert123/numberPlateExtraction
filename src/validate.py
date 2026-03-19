"""Plate validation module for the ANPR system."""

import re

_PLATE_PATTERN = re.compile(r"^R[A-Z]{2}\d{3}[A-Z]$")


def is_valid_plate(text: str) -> bool:
    """Return True iff text matches the Rwandan plate format ^R[A-Z]{2}\\d{3}[A-Z]$."""
    if not text:
        return False
    return _PLATE_PATTERN.fullmatch(text) is not None
