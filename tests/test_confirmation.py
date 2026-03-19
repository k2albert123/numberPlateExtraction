# Feature: anpr-system, Property 7: Confirmation count increments correctly

from unittest.mock import patch

from hypothesis import given, settings
from hypothesis import strategies as st

from src.main import process_plate, reset_buffer, counts


# ---------------------------------------------------------------------------
# Property 7: Confirmation count increments correctly
# Validates: Requirements 6.1, 6.2
# ---------------------------------------------------------------------------

@given(
    n=st.integers(min_value=1, max_value=2),
)
@settings(max_examples=100)
@patch("src.main.save_plate")
def test_confirmation_count_increments_correctly(mock_save, n):
    """For any valid plate observed n times (n < 3), counts[plate] == n."""
    plate = "RAA123A"
    reset_buffer()

    for _ in range(n):
        process_plate(plate)

    assert counts[plate] == n
    mock_save.assert_not_called()


# ---------------------------------------------------------------------------
# Property 8: Confirmation triggers at exactly 3, idempotent after
# Validates: Requirements 6.3, 6.4
# ---------------------------------------------------------------------------

@given(
    n=st.integers(min_value=3, max_value=20),
)
@settings(max_examples=100)
@patch("src.main.save_plate")
def test_confirmation_threshold_idempotent(mock_save, n):
    """For n >= 3 observations, plate is confirmed and save_plate called exactly once."""
    plate = "RAA123A"
    reset_buffer()

    results = []
    for _ in range(n):
        results.append(process_plate(plate))

    # (a) plate is in confirmed after 3rd observation
    from src.main import confirmed
    assert plate in confirmed

    # (b) save_plate called exactly once — no duplicate saves
    assert mock_save.call_count == 1

    # (c) process_plate returned True exactly once (on the 3rd call)
    assert results.count(True) == 1
    assert results[2] is True


# ---------------------------------------------------------------------------
# Unit tests for confirmation logic
# Validates: Requirements 6.3, 6.4
# ---------------------------------------------------------------------------

@patch("src.main.save_plate")
def test_count_below_3_not_confirmed(mock_save):
    """Count < 3 → plate not in confirmed, save_plate not called."""
    from src.main import confirmed
    plate = "RAA123A"
    reset_buffer()

    process_plate(plate)
    process_plate(plate)

    assert plate not in confirmed
    mock_save.assert_not_called()


@patch("src.main.save_plate")
def test_count_equals_3_confirmed_saved_once(mock_save):
    """Count == 3 → plate in confirmed, save_plate called once, 3rd call returns True."""
    from src.main import confirmed
    plate = "RAA123A"
    reset_buffer()

    result1 = process_plate(plate)
    result2 = process_plate(plate)
    result3 = process_plate(plate)

    assert plate in confirmed
    mock_save.assert_called_once()
    assert result3 is True
    assert result1 is False
    assert result2 is False


@patch("src.main.save_plate")
def test_count_above_3_saved_only_once(mock_save):
    """Count > 3 → save_plate called exactly once regardless of extra observations."""
    plate = "RAA123A"
    reset_buffer()

    for _ in range(5):
        process_plate(plate)

    assert mock_save.call_count == 1
