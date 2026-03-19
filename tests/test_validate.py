# Feature: anpr-system, Property 6: is_valid_plate matches exactly the Rwandan format

import re

from hypothesis import given, settings
from hypothesis import strategies as st

from src.validate import is_valid_plate

_REGEX = re.compile(r"^R[A-Z]{2}\d{3}[A-Z]$")


@given(st.text())
@settings(max_examples=100)
def test_is_valid_plate_matches_regex(s: str) -> None:
    """**Validates: Requirements 5.1, 5.4**

    For any string s, is_valid_plate(s) must return True iff s matches the
    Rwandan plate regex, and must never raise an exception.
    """
    expected = bool(_REGEX.fullmatch(s))
    assert is_valid_plate(s) == expected


# Unit tests for is_valid_plate — Task 6.3
# Validates: Requirements 5.1, 5.4

import pytest


@pytest.mark.parametrize("plate, expected", [
    ("", False),           # empty string
    ("RAA123A", True),     # valid
    ("RZZ999Z", True),     # valid
    ("AA123A", False),     # missing leading R
    ("RAA1234", False),    # too many digits / wrong format
    ("raa123a", False),    # lowercase
])
def test_is_valid_plate_examples(plate: str, expected: bool) -> None:
    assert is_valid_plate(plate) == expected
