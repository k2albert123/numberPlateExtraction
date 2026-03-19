# Feature: anpr-system, Property 3: align_plate output meets minimum dimensions

import numpy as np
from hypothesis import given, settings
from hypothesis.extra.numpy import arrays
from hypothesis import strategies as st

from src.align import align_plate


# Property 3: align_plate output meets minimum dimensions
# Validates: Requirements 3.1, 3.5, 3.6
@settings(max_examples=100)
@given(
    roi=arrays(
        dtype=np.uint8,
        shape=st.tuples(
            st.integers(min_value=1, max_value=120),  # height
            st.integers(min_value=1, max_value=320),  # width
            st.just(3),                                # BGR channels
        ),
    )
)
def test_align_plate_output_meets_minimum_dimensions(roi):
    result = align_plate(roi)
    h, w = result.shape[:2]
    assert h >= 30, f"output height {h} < 30"
    assert w >= 100, f"output width {w} < 100"


# Feature: anpr-system, Property 4: Corner ordering is consistent and idempotent
# Validates: Requirements 3.2
@settings(max_examples=100)
@given(
    pts=st.lists(
        st.tuples(
            st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
            st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
        ),
        min_size=4,
        max_size=4,
    )
)
def test_order_points_consistent_and_idempotent(pts):
    from src.align import order_points

    pts_array = np.array(pts, dtype="float32")
    ordered_once = order_points(pts_array)
    ordered_twice = order_points(ordered_once)

    # Idempotence: applying order_points twice yields the same result
    assert np.allclose(ordered_once, ordered_twice), (
        f"order_points is not idempotent: first={ordered_once}, second={ordered_twice}"
    )

    # Correct ordering: top-left has smallest x+y sum, bottom-right has largest
    sums = [float(p[0] + p[1]) for p in ordered_once]
    assert sums[0] <= min(sums) + 1e-3, f"top-left should have smallest sum, got sums={sums}"
    assert sums[2] >= max(sums) - 1e-3, f"bottom-right should have largest sum, got sums={sums}"

    # top-right has smallest diff (y - x), bottom-left has largest
    diffs = [float(p[1] - p[0]) for p in ordered_once]
    assert diffs[1] <= min(diffs) + 1e-3, f"top-right should have smallest diff, got diffs={diffs}"
    assert diffs[3] >= max(diffs) - 1e-3, f"bottom-left should have largest diff, got diffs={diffs}"


# Unit tests for align_plate — Task 3.5
# Requirements: 3.5, 3.6

def test_align_plate_solid_colour_returns_roi_unchanged_or_resized():
    """Solid-colour ROI has no detectable corners → fallback path, output ≥ 100×30."""
    # A uniform grey image produces no usable contour with 4 corners.
    roi = np.full((50, 150, 3), 128, dtype=np.uint8)
    result = align_plate(roi)
    h, w = result.shape[:2]
    assert h >= 30, f"height {h} < 30"
    assert w >= 100, f"width {w} < 100"


def test_align_plate_solid_colour_small_returns_resized():
    """Solid-colour ROI smaller than minimum → resized to at least 100×30."""
    roi = np.zeros((10, 20, 3), dtype=np.uint8)
    result = align_plate(roi)
    h, w = result.shape[:2]
    assert h >= 30, f"height {h} < 30"
    assert w >= 100, f"width {w} < 100"


def test_align_plate_output_dimensions_always_meet_minimum():
    """Output dimensions are always ≥ 100×30 for a variety of input sizes."""
    sizes = [(30, 100), (1, 1), (200, 400), (50, 50)]
    for (ih, iw) in sizes:
        roi = np.random.randint(0, 256, (ih, iw, 3), dtype=np.uint8)
        result = align_plate(roi)
        h, w = result.shape[:2]
        assert h >= 30, f"input {ih}×{iw}: output height {h} < 30"
        assert w >= 100, f"input {ih}×{iw}: output width {w} < 100"


def test_align_plate_already_large_solid_colour_meets_minimum():
    """Solid-colour ROI already larger than minimum → output still meets minimum dimensions."""
    roi = np.full((60, 200, 3), 200, dtype=np.uint8)
    result = align_plate(roi)
    h, w = result.shape[:2]
    assert h >= 30, f"height {h} < 30"
    assert w >= 100, f"width {w} < 100"
