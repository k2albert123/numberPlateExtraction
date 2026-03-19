"""Storage module for persisting detected licence plates to CSV."""

import csv
import datetime
import logging
import pathlib

logger = logging.getLogger(__name__)

CSV_PATH = pathlib.Path("data/plates.csv")


def save_plate(plate_text: str) -> None:
    """Append plate_text + ISO 8601 UTC timestamp to data/plates.csv.

    Creates the file with a header row if it does not exist.
    Logs and swallows any I/O errors.
    """
    try:
        timestamp = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds")
        file_exists = CSV_PATH.exists()
        CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
        with CSV_PATH.open("a", newline="") as fh:
            writer = csv.writer(fh)
            if not file_exists:
                writer.writerow(["plate", "timestamp"])
            writer.writerow([plate_text, timestamp])
    except OSError as exc:
        logger.error("Failed to save plate %r: %s", plate_text, exc)
