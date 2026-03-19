# ANPR System — Rwandan License Plate Recognition

A real-time Automatic Number Plate Recognition (ANPR) pipeline built in Python using OpenCV and Tesseract OCR. Implements the three-step approach from *Car Number Plate Extraction in Three Steps* (Baziramwabo): Detection → Alignment → OCR, extended with validation, confirmation, and CSV storage.

**Student:** KWIZERA Albert  
**Class:** Y3C

---

## Pipeline Overview

```
Webcam → Detect → Align → OCR → Validate → Confirm → Save to CSV
```

1. **Detect** — finds rectangular plate-like regions using contour detection (aspect ratio 2.0–5.0, area ≥ 1000 px²)
2. **Align** — applies a 4-point perspective transform to straighten skewed plates
3. **OCR** — preprocesses with adaptive thresholding + median blur, then runs Tesseract (PSM 8, alphanumeric whitelist)
4. **Validate** — checks the result against the Rwandan plate format `^R[A-Z]{2}\d{3}[A-Z]$` (e.g. `RAA123A`)
5. **Confirm** — requires 3 consistent readings before accepting a plate
6. **Save** — appends confirmed plates with ISO 8601 timestamps to `data/plates.csv`

---

## Project Structure

```
anpr-project/
├── README.md
├── requirements.txt
├── src/
│   ├── detect.py       # plate detector
│   ├── align.py        # perspective aligner
│   ├── ocr.py          # OCR engine
│   ├── validate.py     # format validator
│   ├── storage.py      # CSV writer
│   └── main.py         # pipeline orchestrator
├── data/
│   └── plates.csv      # confirmed plates log
├── tests/
│   ├── test_detect.py
│   ├── test_align.py
│   ├── test_ocr.py
│   ├── test_validate.py
│   ├── test_confirmation.py
│   ├── test_storage.py
│   └── test_main.py
└── screenshots/
    ├── detection.png
    ├── alignment.png
    └── ocr.png
```

---

## Installation

**Prerequisites:** Python 3.10+, [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) installed and on your PATH.

```bash
# Clone the repo
git clone <your-repo-url>
cd anpr-project

# Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

---

## Running the System

```bash
python -m src.main
```

- A window titled **"ANPR System"** opens showing the live webcam feed with green bounding boxes and OCR text overlaid on detected plates.
- A second window **"Aligned Plate"** shows the perspective-corrected plate image.
- Confirmed plates appear in the top-left corner of the main window and are saved to `data/plates.csv`.
- Press **`q`** to quit.

---

## Running Tests

```bash
python -m pytest tests/ -v
```

The test suite includes both property-based tests (Hypothesis, 100 examples each) and unit tests covering all pipeline stages and error paths.

---

## Screenshots

> Add screenshots from real-world testing below.

| Detection | Alignment | OCR Result |
|-----------|-----------|------------|
| ![detection](screenshots/detection.png) | ![alignment](screenshots/alignment.png) | ![ocr](screenshots/ocr.png) |

---

## Reference

Baziramwabo, G. (2023). *Car Number Plate Extraction in Three Steps — Detection, Alignment, and OCR*. ResearchGate.  
https://www.researchgate.net/publication/401839465_Car_Number_Plate_Extraction_in_Three_Steps
