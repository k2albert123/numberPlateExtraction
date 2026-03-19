# Feature: anpr-system, Property 9: save_plate appends a correctly formatted row

import csv
import datetime
import re
import tempfile
import pathlib
from unittest.mock import patch

from hypothesis import given, settings, strategies as st

import src.storage
from src.storage import save_plate

# Strategy: 7-character strings of ASCII uppercase letters and digits
plate_strategy = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Nd"),
        max_codepoint=127,  # restrict to ASCII range
    ),
    min_size=7,
    max_size=7,
)

ISO_8601_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")


# Property 9: save_plate appends a correctly formatted row
# Validates: Requirements 7.1, 7.2, 7.4
@settings(max_examples=100)
@given(plate_text=plate_strategy)
def test_save_plate_appends_correctly_formatted_row(plate_text):
    """Property 9: save_plate appends a correctly formatted row."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_csv = pathlib.Path(tmp_dir) / "plates.csv"

        with patch.object(src.storage, "CSV_PATH", tmp_csv):
            if tmp_csv.exists():
                with tmp_csv.open(newline="") as fh:
                    before_rows = list(csv.reader(fh))
                before_data_count = len(before_rows) - 1
            else:
                before_data_count = 0

            save_plate(plate_text)

            with tmp_csv.open(newline="") as fh:
                rows = list(csv.reader(fh))

        assert len(rows) >= 2
        assert rows[0] == ["plate", "timestamp"]

        data_rows = rows[1:]
        assert len(data_rows) == before_data_count + 1

        last_row = data_rows[-1]
        assert last_row[0] == plate_text

        timestamp = last_row[1]
        assert ISO_8601_PATTERN.match(timestamp), (
            f"Timestamp {timestamp!r} does not match ISO 8601 pattern"
        )
        datetime.datetime.fromisoformat(timestamp)


# Unit tests for save_plate
# Validates: Requirements 7.3, 7.4, 7.5

import logging
from unittest.mock import patch, mock_open


def test_save_plate_creates_file_with_header(tmp_path):
    """Fresh filesystem → file created with header row and one data row."""
    csv_path = tmp_path / "plates.csv"

    with patch.object(src.storage, "CSV_PATH", csv_path):
        save_plate("RAA123A")

    assert csv_path.exists()
    with csv_path.open(newline="") as fh:
        rows = list(csv.reader(fh))

    assert rows[0] == ["plate", "timestamp"]
    assert rows[1][0] == "RAA123A"


def test_save_plate_appends_without_duplicate_header(tmp_path):
    """Existing file → header not duplicated, row appended."""
    csv_path = tmp_path / "plates.csv"

    with patch.object(src.storage, "CSV_PATH", csv_path):
        save_plate("RAA123A")
        save_plate("RAA123A")

    with csv_path.open(newline="") as fh:
        rows = list(csv.reader(fh))

    header_rows = [r for r in rows if r == ["plate", "timestamp"]]
    data_rows = [r for r in rows if r != ["plate", "timestamp"]]

    assert len(header_rows) == 1
    assert len(data_rows) == 2


def test_save_plate_logs_io_error_and_does_not_raise(tmp_path, caplog):
    """I/O error → logged, no exception raised."""
    csv_path = tmp_path / "plates.csv"

    with patch.object(src.storage, "CSV_PATH", csv_path):
        with patch("pathlib.Path.open", side_effect=OSError("disk full")):
            with caplog.at_level(logging.ERROR, logger="src.storage"):
                save_plate("RAA123A")  # must not raise

    assert any("RAA123A" in record.message for record in caplog.records)
