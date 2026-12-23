"""Pipeline C: rendered page images -> local vision LLM.

Page choice uses the PDF text layer (first two pages plus up to two keyword pages)
because selecting pages is a cheap text task. The model itself only receives images.
The prompt, schema, normalisation and fallback ladder match Pipelines A and B.

Fallback ladder (for context or memory errors):
  four pages at base DPI -> three -> two, then the same steps at 100 DPI.

Usage:
  python src/pipeline_c.py --version v2       # published C_v2 dev run -> results/pred_C_v2_dev.jsonl
  python src/pipeline_c.py 3                  # first 3 contracts
  python src/pipeline_c.py Virtual Airspan    # contract filenames containing these words
  python src/pipeline_c.py --dpi 100 3        # override the base render DPI
"""

import argparse
import json
import time
from pathlib import Path

import pymupdf

from config import GOLD_DEV_PATH, RESULTS, ROOT, VERSION, VISION_DPI
from extract import extract_from_images
from pipeline_a import (
    VERSION_OPTIONS,
    add_pipeline_arguments,
    pdf_pages,
    resolve_gold_path,
    resolve_prediction_path,
)

RETRY_HINTS = (
    "context length",
    "out of memory",
    "outofmemory",
    "oom",
    "allocate",
    "memory error",
    "cuda",
    "resource exhausted",
    "too large",
)


def fallback_ladder(base_dpi):
    """Return (max_extra_keyword_pages, dpi) pairs for the fallback ladder."""
    steps = [(2, base_dpi), (1, base_dpi), (0, base_dpi)]
    if base_dpi != 100:
        steps += [(2, 100), (1, 100), (0, 100)]
    seen, ordered = set(), []
    for step in steps:
        if step not in seen:
            seen.add(step)
            ordered.append(step)
    return ordered


def render_pages(pdf_path, indices, dpi):
    """Render the chosen pages to PNG bytes with PyMuPDF."""
    document = pymupdf.open(pdf_path)
    try:
        return [
            document[index].get_pixmap(dpi=dpi).tobytes("png") for index in indices
        ]
    finally:
        document.close()


def run_contract(contract, version=None, base_dpi=VISION_DPI):
    """Run the fallback ladder over page images and return one prediction result."""
    version = version or VERSION
    prompt, page_selector, json_retries = VERSION_OPTIONS[version]
    pdf_path = ROOT / contract["pdf_path"]
    pages = pdf_pages(pdf_path)

    result, selected, dpi, image_kb, read_secs = None, [], base_dpi, 0, 0.0
    for max_extra, dpi in fallback_ladder(base_dpi):
        start = time.time()
        selected = page_selector(pages, max_extra=max_extra)
        images = render_pages(pdf_path, selected, dpi)
        read_secs = round(time.time() - start, 1)
        image_kb = sum(len(image) for image in images) // 1024
        result = extract_from_images(
            images, prompt=prompt, json_retries=json_retries
        )
        if result["error"] and any(
            hint in result["error"].lower() for hint in RETRY_HINTS
        ):
            continue

        return {
            **result,
            "input_mode": f"img{len(selected)}p@{dpi}",
            "pages_sent": [index + 1 for index in selected],
            "dpi": dpi,
            "image_kb": image_kb,
            "read_secs": read_secs,
        }

    return {
        **result,
        "input_mode": "failed",
        "pages_sent": [index + 1 for index in selected],
        "dpi": dpi,
        "image_kb": image_kb,
        "read_secs": read_secs,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_pipeline_arguments(parser)
    parser.add_argument(
        "--dpi",
        type=int,
        default=VISION_DPI,
        help="base render DPI for page images (default: config.VISION_DPI)",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    version = args.version
    limit = next((int(value) for value in args.only if value.isdigit()), None)
    only = [value.lower() for value in args.only if not value.isdigit()]

    gold_path = resolve_gold_path(args.gold) if args.gold else GOLD_DEV_PATH
    all_gold = json.loads(gold_path.read_text(encoding="utf-8"))
    out = resolve_prediction_path("C", version, gold_path, args.out)

    gold = all_gold[:limit]
    if only:
        gold = [
            contract
            for contract in gold
            if any(word in contract["filename"].lower() for word in only)
        ]

    done = set()
    if out.exists():
        done = {
            row["filename"]
            for row in map(json.loads, out.open(encoding="utf-8"))
            if not row.get("error")
        }

    print(
        f"Pipeline C | version {version} | gold {gold_path.name} | out {out.name} | "
        f"{len(gold)} selected, {len(done)} already done",
        flush=True,
    )

    for index, contract in enumerate(gold, 1):
        if contract["filename"] in done:
            continue
        result = run_contract(contract, version=version, base_dpi=args.dpi)
        row = {
            "filename": contract["filename"],
            "pipeline": "C",
            "version": version,
            "n_pages": contract["n_pages"],
            **result,
        }
        with out.open("a", encoding="utf-8") as prediction_file:
            prediction_file.write(json.dumps(row) + "\n")

        error_text = f"ERROR {result['error'][:60]}" if result["error"] else ""
        print(
            f"[{index}/{len(gold)}] {contract['n_pages']:>3} pages | "
            f"{result['input_mode']} | images {len(result['pages_sent'])}p "
            f"{result['image_kb']} KB | tok_in {result.get('tokens_in')} | "
            f"{result['llm_secs']}s {error_text}",
            flush=True,
        )


if __name__ == "__main__":
    main()
