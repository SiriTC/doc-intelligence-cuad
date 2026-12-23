"""Project paths and model/runtime settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
GOLD_DEV_PATH = RESULTS / "gold_dev.json"
GOLD_TEST_PATH = RESULTS / "gold_test.json"
AUDIT_RULES_PATH = RESULTS / "gold_audit_rules.json"
OCR_DIR = RESULTS / "ocr"

MODEL = "qwen3.5:4b"
NUM_CTX = 12288
VERSION = "v3"  # current prompt/page-selection version for Pipeline A

VISION_DPI = 150  # base render resolution for Pipeline C
OCR_DPI = 200  # render resolution for Pipeline B OCR
TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
