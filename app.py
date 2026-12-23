"""Streamlit demo: upload a contract PDF and inspect one pipeline's extraction.

Run:
  streamlit run app.py

Pipeline versions:
  A uses the current v3 prompt.
  B and C use the frozen v2 prompt, matching the published modality comparison.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import pymupdf
import streamlit as st

# Make sibling modules in src/ importable when running `streamlit run app.py`.
SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import OCR_DPI, VERSION, VISION_DPI
from ocr import ocr_pdf_pages
from pipeline_a import pdf_pages, run_contract as run_text_contract
from pipeline_c import run_contract as run_image_contract

PIPELINE_VERSIONS = {"A": VERSION, "B": "v2", "C": "v2"}
PIPELINE_LABELS = {
    "A": "A - PDF text layer",
    "B": "B - Tesseract OCR text",
    "C": "C - Page images (vision model)",
}


def pdf_page_count(pdf_path: Path) -> int:
    """Return the number of pages in a PDF."""
    with pymupdf.open(pdf_path) as document:
        return len(document)


def run_pipeline(pdf_path: Path, pipeline_key: str) -> dict:
    """Run one pipeline on a local PDF and return prediction, timings and pages sent.

    Parameters
    ----------
    pdf_path:
        Path to the uploaded PDF.
    pipeline_key:
        One of "A" (PDF text layer), "B" (Tesseract OCR text) or "C" (page images).
    """
    if pipeline_key not in PIPELINE_VERSIONS:
        raise ValueError(f"Unknown pipeline: {pipeline_key}")

    version = PIPELINE_VERSIONS[pipeline_key]
    start = time.time()
    total_pages = pdf_page_count(pdf_path)

    if pipeline_key == "A":
        pages = pdf_pages(pdf_path)
        result = run_text_contract(pages, version=version)
    elif pipeline_key == "B":
        pages = ocr_pdf_pages(pdf_path, dpi=OCR_DPI)
        result = run_text_contract(pages, version=version)
    else:
        contract = {
            "filename": pdf_path.name,
            "pdf_path": str(pdf_path),
            "n_pages": total_pages,
        }
        result = run_image_contract(
            contract, version=version, base_dpi=VISION_DPI
        )

    return {
        "pipeline": pipeline_key,
        "version": version,
        "prediction": result.get("pred"),
        "error": result.get("error"),
        "input_mode": result.get("input_mode"),
        "pages_sent": result.get("pages_sent") or [],
        "total_pages": total_pages,
        "llm_secs": result.get("llm_secs"),
        "dpi": result.get("dpi"),
        "image_kb": result.get("image_kb"),
        "total_secs": round(time.time() - start, 1),
    }


def run_pipeline_on_pdf_bytes(
    pdf_bytes: bytes, pipeline_key: str, filename: str = "contract.pdf"
) -> dict:
    """Save uploaded bytes to a temporary PDF, run the pipeline and clean up."""
    safe_name = Path(filename).name or "contract.pdf"
    with tempfile.TemporaryDirectory() as temp_dir:
        pdf_path = Path(temp_dir) / safe_name
        pdf_path.write_bytes(pdf_bytes)
        return run_pipeline(pdf_path, pipeline_key)


def _format_pages_sent(pages_sent: list[int]) -> str:
    """Format a page list as '1, 2, 7' for display."""
    return ", ".join(str(page) for page in pages_sent) if pages_sent else "none"


def main():
    st.set_page_config(
        page_title="Contract Field Extraction",
        page_icon=":page_facing_up:",
        layout="wide",
    )
    st.title("Contract Field Extraction")
    st.caption(
        "Upload a contract PDF and extract six fields as JSON with a local "
        "4B-parameter model (qwen3.5:4b via Ollama). No cloud API is used."
    )

    with st.sidebar:
        st.header("Pipeline")
        pipeline_key = st.radio(
            "Input modality",
            options=["A", "B", "C"],
            format_func=lambda key: PIPELINE_LABELS[key],
            help=(
                "A reads the PDF text layer, B OCRs page images with Tesseract, "
                "and C sends page images directly to the vision model."
            ),
        )
        st.caption(
            f"Prompt version: {PIPELINE_VERSIONS[pipeline_key]}. "
            "B and C use the frozen v2 prompt to match the published comparison."
        )
        if pipeline_key == "B":
            st.info(
                "OCR runs on upload and can take several seconds per page, "
                "so long contracts may take a while."
            )
        elif pipeline_key == "C":
            st.info(
                "The page-selection step uses the PDF text layer, while the model "
                "only receives rendered page images."
            )

    uploaded_file = st.file_uploader("Contract PDF", type=["pdf"])
    run_clicked = st.button(
        "Extract fields", type="primary", disabled=uploaded_file is None
    )

    if run_clicked and uploaded_file is not None:
        with st.spinner(
            f"Running Pipeline {pipeline_key} (local model; this can take about a minute)..."
        ):
            try:
                result = run_pipeline_on_pdf_bytes(
                    uploaded_file.getvalue(), pipeline_key, uploaded_file.name
                )
            except Exception as error:
                st.error(f"Extraction failed: {error}")
                return

        if result["error"]:
            st.error(f"Extraction failed: {result['error']}")
            return

        metric_columns = st.columns(4)
        metric_columns[0].metric("Total time", f"{result['total_secs']:.1f} s")
        metric_columns[1].metric("Model time", f"{result['llm_secs']:.1f} s")
        metric_columns[2].metric("Pages sent", len(result["pages_sent"]))
        metric_columns[3].metric("PDF pages", result["total_pages"])

        st.write(
            f"**Pages sent to the model:** {_format_pages_sent(result['pages_sent'])} "
            f"({result['input_mode']})"
        )

        st.subheader("Extracted JSON")
        st.json(result["prediction"])
        st.download_button(
            "Download JSON",
            data=json.dumps(result["prediction"], indent=2),
            file_name="extracted_fields.json",
            mime="application/json",
        )

        with st.expander("Run details"):
            st.write(
                {
                    "pipeline": result["pipeline"],
                    "prompt_version": result["version"],
                    "input_mode": result["input_mode"],
                    "pages_sent": result["pages_sent"],
                    "total_seconds": result["total_secs"],
                    "model_seconds": result["llm_secs"],
                    "render_dpi": result["dpi"],
                    "image_kb": result["image_kb"],
                }
            )


if __name__ == "__main__":
    main()
