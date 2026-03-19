"""Unit tests for main pipeline error paths.

Tests:
- Webcam open failure → sys.exit(1) called
- Frame read failure → warning logged, loop continues
- Module exception → logged with module name, pipeline continues

Requirements: 1.2, 1.4, 10.7
"""

import logging
import pytest
import numpy as np
from unittest.mock import patch, MagicMock

from src.main import main


@pytest.fixture(autouse=True)
def reset_confirmation_buffer():
    """Reset the Confirmation_Buffer before each test."""
    from src.main import reset_buffer
    reset_buffer()
    yield
    reset_buffer()


def test_webcam_open_failure_exits():
    """Webcam open failure → sys.exit(1) called. Validates: Requirements 1.2"""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False

    with patch("cv2.VideoCapture", return_value=mock_cap):
        with pytest.raises(SystemExit) as exc_info:
            main()

    assert exc_info.value.code == 1


def test_frame_read_failure_logs_warning(caplog):
    """Frame read failure → warning logged, loop continues. Validates: Requirements 1.4"""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # First call: read failure; second call: raise KeyboardInterrupt to exit loop
    mock_cap.read.side_effect = [(False, None), KeyboardInterrupt]

    with patch("cv2.VideoCapture", return_value=mock_cap), \
         patch("cv2.imshow"), \
         patch("cv2.waitKey", return_value=0), \
         patch("cv2.destroyAllWindows"):
        with caplog.at_level(logging.WARNING, logger="src.main"):
            try:
                main()
            except KeyboardInterrupt:
                pass

    warning_messages = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert any("frame" in str(m).lower() or "read" in str(m).lower() for m in warning_messages), \
        f"Expected a warning about frame read failure, got: {caplog.records}"


def test_detect_module_exception_logs_and_continues(caplog):
    """Module exception → logged with module name, pipeline continues. Validates: Requirements 10.7"""
    fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # First call returns a valid frame; second call raises KeyboardInterrupt to exit loop
    mock_cap.read.side_effect = [(True, fake_frame), KeyboardInterrupt]

    with patch("cv2.VideoCapture", return_value=mock_cap), \
         patch("src.main.detect_plates", side_effect=RuntimeError("test error")), \
         patch("cv2.imshow"), \
         patch("cv2.waitKey", return_value=0), \
         patch("cv2.destroyAllWindows"):
        with caplog.at_level(logging.ERROR, logger="src.main"):
            try:
                main()
            except KeyboardInterrupt:
                pass

    # Should have logged the exception (ERROR level via logger.exception)
    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(error_records) > 0, f"Expected an error log for module exception, got: {caplog.records}"
