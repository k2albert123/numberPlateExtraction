# Feature: anpr-system, Property 5: extract_text returns clean uppercase alphanumeric string

import re
from unittest.mock import patch

import cv2
import numpy as np
from hypothesis import given, settings
from hypothesis.extra.numpy import arrays
from hypothesis import strategies as st

from src.ocr import extract_text


# Property 5: extract_text returns clean uppercase alphanumeric string
# Validates: Requirements 4.1, 4.5, 4.6, 4.7
@settings(max_examples=100)
@given(
    image=arrays(
        dtype=np.uint8,
        shape=st.tuples(
            st.integers(min_value=1, max_value=120),  # height
            st.integers(min_value=1, max_value=320),  # width
            st.just(3),                                # BGR channels
        ),
    ),
    mock_text=st.one_of(st.just("RAA123A"), st.just("")),
)
def test_extract_text_returns_clean_uppercase_alphanumeric(image, mock_text):
    """
    For any image, extract_text must return a str containing only [A-Z0-9]
    (or empty string), with no leading/trailing whitespace, and must not raise.
    """
    with patch("pytesseract.image_to_string", return_value=mock_text):
        result = extract_text(image)

    assert isinstance(result, str), f"expected str, got {type(result)}"
    assert result == result.strip(), f"result has leading/trailing whitespace: {result!r}"
    assert re.fullmatch(r"[A-Z0-9]*", result) is not None, (
        f"result contains non-alphanumeric characters: {result!r}"
    )


# Feature: anpr-system, Property 10: OCR config round-trip serialisation

import json

odd_ints = st.integers(min_value=1, max_value=99).filter(lambda x: x % 2 == 1)

# Property 10: OCR config round-trip serialisation
# Validates: Requirements 9.4
@settings(max_examples=100)
@given(
    cfg=st.fixed_dictionaries({
        "blur_kernel": odd_ints,
        "block_size": odd_ints,
        "threshold_c": st.integers(min_value=0, max_value=50),
    })
)
def test_ocr_config_json_round_trip(cfg):
    """
    For any valid OCR config dict, serialising to JSON and deserialising
    must produce a dict equal to the original.
    """
    assert json.loads(json.dumps(cfg)) == cfg


# Feature: anpr-system, Property 11: Default config equivalence
# Validates: Requirements 9.3
@settings(max_examples=100)
@given(
    image=arrays(
        dtype=np.uint8,
        shape=st.tuples(
            st.integers(min_value=1, max_value=120),  # height
            st.integers(min_value=1, max_value=320),  # width
            st.just(3),                                # BGR channels
        ),
    )
)
def test_default_config_equals_explicit_defaults(image):
    """
    Property 11: Default config equals explicit default dict.
    For any image, extract_text(img) must equal
    extract_text(img, {"blur_kernel":3,"block_size":11,"threshold_c":2}).
    """
    with patch("pytesseract.image_to_string", return_value="RAA123A"):
        result_default = extract_text(image)
        result_explicit = extract_text(image, {"blur_kernel": 3, "block_size": 11, "threshold_c": 2})

    assert result_default == result_explicit, (
        f"Default config result {result_default!r} != explicit defaults result {result_explicit!r}"
    )


# Unit tests for extract_text — Task 5.5
# Requirements: 4.7, 9.2

import logging
import pytesseract


def test_extract_text_returns_empty_on_tesseract_error(caplog):
    """Tesseract exception → returns "" and logs error."""
    image = np.zeros((50, 150, 3), dtype=np.uint8)

    with patch("pytesseract.image_to_string", side_effect=pytesseract.TesseractError(1, "mock error")):
        with caplog.at_level(logging.ERROR, logger="src.ocr"):
            result = extract_text(image)

    assert result == ""
    assert any("Tesseract" in record.message or "tesseract" in record.message.lower()
               for record in caplog.records), "Expected an error log entry for Tesseract failure"


def test_extract_text_applies_custom_config():
    """Custom config values are forwarded to cv2.medianBlur and cv2.adaptiveThreshold."""
    image = np.zeros((50, 150, 3), dtype=np.uint8)
    custom_config = {"blur_kernel": 5, "block_size": 15, "threshold_c": 4}

    blur_calls = []
    threshold_calls = []

    original_blur = cv2.medianBlur
    original_threshold = cv2.adaptiveThreshold

    def mock_blur(src, ksize):
        blur_calls.append(ksize)
        return original_blur(src, ksize)

    def mock_threshold(src, maxval, adaptive_method, threshold_type, block_size, C):
        threshold_calls.append({"block_size": block_size, "C": C})
        return original_threshold(src, maxval, adaptive_method, threshold_type, block_size, C)

    with patch("cv2.medianBlur", side_effect=mock_blur), \
         patch("cv2.adaptiveThreshold", side_effect=mock_threshold), \
         patch("pytesseract.image_to_string", return_value="RAA123A"):
        extract_text(image, custom_config)

    assert blur_calls, "cv2.medianBlur was not called"
    assert blur_calls[-1] == 5, f"Expected blur_kernel=5, got {blur_calls[-1]}"

    assert threshold_calls, "cv2.adaptiveThreshold was not called"
    assert threshold_calls[-1]["block_size"] == 15, (
        f"Expected block_size=15, got {threshold_calls[-1]['block_size']}"
    )
    assert threshold_calls[-1]["C"] == 4, (
        f"Expected threshold_c=4, got {threshold_calls[-1]['C']}"
    )
