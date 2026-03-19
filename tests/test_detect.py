# Feature: anpr-system, Property 1: detect_plates always returns a list

import numpy as np
from hypothesis import given, settings
from hypothesis.extra.numpy import arrays
from hypothesis import strategies as st

from src.detect import detect_plates


# Property 1: detect_plates always returns a list
# Validates: Requirements 2.1, 2.5
@settings(max_examples=100)
@given(
    frame=arrays(
        dtype=np.uint8,
        shape=st.tuples(
            st.integers(min_value=10, max_value=240),  # height
            st.integers(min_value=10, max_value=320),  # width
            st.just(3),                                 # BGR channels
        ),
    )
)
def test_detect_plates_always_returns_list(frame):
    result = detect_plates(frame)
    assert isinstance(result, list)


# Feature: anpr-system, Property 2: All returned candidates satisfy detection filters

# Property 2: All returned candidates satisfy detection filters
# Validates: Requirements 2.3, 2.4
@settings(max_examples=100)
@given(
    rect_x=st.integers(min_value=0, max_value=50),
    rect_y=st.integers(min_value=0, max_value=50),
    rect_w=st.integers(min_value=60, max_value=200),
    rect_h=st.integers(min_value=20, max_value=60),
)
def test_detect_plates_candidates_satisfy_filters(rect_x, rect_y, rect_w, rect_h):
    # Build a synthetic frame large enough to contain the rectangle
    frame_h = rect_y + rect_h + 20
    frame_w = rect_x + rect_w + 20
    frame = np.zeros((frame_h, frame_w, 3), dtype=np.uint8)

    # Draw a bright white-filled rectangle with a dark border to create detectable edges
    cv2_x1, cv2_y1 = rect_x, rect_y
    cv2_x2, cv2_y2 = rect_x + rect_w, rect_y + rect_h
    frame[cv2_y1:cv2_y2, cv2_x1:cv2_x2] = 255  # white fill

    import cv2
    cv2.rectangle(frame, (cv2_x1, cv2_y1), (cv2_x2, cv2_y2), (0, 0, 0), 2)  # black border

    candidates = detect_plates(frame)

    for candidate in candidates:
        x, y, w, h = candidate["bbox"]
        assert h > 0, "bbox height must be positive"
        ratio = w / h
        area = w * h
        assert 2.0 <= ratio <= 5.0, f"aspect ratio {ratio} out of [2.0, 5.0]"
        assert area >= 1000, f"area {area} < 1000"


# Unit tests for detect_plates — Requirements 2.5

def test_detect_plates_blank_frame_returns_empty():
    """Blank/black frame should return an empty list."""
    frame = np.zeros((100, 300, 3), dtype=np.uint8)
    result = detect_plates(frame)
    assert result == []


def test_detect_plates_random_noise_no_exception():
    """Random-noise frame should not raise any exception."""
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, size=(100, 300, 3), dtype=np.uint8)
    try:
        result = detect_plates(frame)
    except Exception as exc:
        raise AssertionError(f"detect_plates raised an exception on noisy frame: {exc}")
    assert isinstance(result, list)
