"""Pipeline B preprocessing: render PDF pages and OCR them with Tesseract.

Usage:
  python src/ocr.py          # OCR all 50 dev contracts into results/ocr/*.json
  python src/ocr.py 3        # first 3 contracts

Existing OCR files are skipped, so the command can resume.
"""

import json
import sys
import time
from pathlib import Path

import pymupdf
import pytesseract
from PIL import Image as PILImage

from config import GOLD_DEV_PATH, OCR_DIR, OCR_DPI, ROOT, TESSERACT_CMD

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def ocr_pdf_pages(pdf_path, dpi=OCR_DPI):
    """Render each PDF page and return the OCR text for each page."""
    texts = []
    with pymupdf.open(pdf_path) as document:
        for page in document:
            pixmap = page.get_pixmap(dpi=dpi)
            image = PILImage.frombytes(
                "RGB", (pixmap.width, pixmap.height), pixmap.samples
            )
            texts.append(pytesseract.image_to_string(image))
    return texts


def save_ocr_pages(contract, output_dir=OCR_DIR, dpi=OCR_DPI):
    """OCR one contract and save its page texts as JSON; return elapsed seconds."""
    start = time.time()
    texts = ocr_pdf_pages(ROOT / contract["pdf_path"], dpi=dpi)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{Path(contract['filename']).stem}.json"
    output_path.write_text(json.dumps(texts), encoding="utf-8")
    return time.time() - start


def main():
    OCR_DIR.mkdir(parents=True, exist_ok=True)
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    gold = json.loads(GOLD_DEV_PATH.read_text(encoding="utf-8"))[:limit]

    for index, contract in enumerate(gold, 1):
        output_path = OCR_DIR / f"{Path(contract['filename']).stem}.json"
        if output_path.exists():
            continue
        seconds = save_ocr_pages(contract)
        print(
            f"[{index}/{len(gold)}] {contract['n_pages']:>3} pages | "
            f"{seconds:.1f}s ({seconds / contract['n_pages']:.1f}s/page)"
        )


if __name__ == "__main__":
    main()
