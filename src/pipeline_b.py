"""Pipeline B: Tesseract OCR text -> local LLM.

Uses the same prompt, schema, normalisation and fallback ladder as Pipeline A;
only the page text source differs (OCR JSON instead of the PDF text layer).

Prepare OCR text first with `python src/ocr.py`. Usage:
  python src/pipeline_b.py --version v2        # published B_v2 dev run -> results/pred_B_v2_dev.jsonl
  python src/pipeline_b.py 3                   # first 3 contracts
  python src/pipeline_b.py Virtual Airspan     # contract filenames containing these words
"""

import argparse
import json
import time
from pathlib import Path

from config import GOLD_DEV_PATH, OCR_DIR, RESULTS, ROOT, VERSION
from pipeline_a import (
    add_pipeline_arguments,
    resolve_gold_path,
    resolve_prediction_path,
    run_contract,
)


def load_ocr_pages(contract, ocr_dir=OCR_DIR):
    """Load cached OCR page text for one contract."""
    json_path = ocr_dir / f"{Path(contract['filename']).stem}.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"Missing OCR cache {json_path.name}. Run `python src/ocr.py` first."
        )
    pages = json.loads(json_path.read_text(encoding="utf-8"))
    if pages and not pages[-1].strip():
        pages = pages[:-1]
    if len(pages) != contract["n_pages"]:
        print(
            f"  warning: {len(pages)} OCR pages vs {contract['n_pages']} PDF pages"
        )
    return pages


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    return add_pipeline_arguments(parser).parse_args(argv)


def main():
    args = parse_args()
    version = args.version
    limit = next((int(value) for value in args.only if value.isdigit()), None)
    only = [value.lower() for value in args.only if not value.isdigit()]

    gold_path = resolve_gold_path(args.gold) if args.gold else GOLD_DEV_PATH
    all_gold = json.loads(gold_path.read_text(encoding="utf-8"))
    out = resolve_prediction_path("B", version, gold_path, args.out)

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
        f"Pipeline B | version {version} | gold {gold_path.name} | out {out.name} | "
        f"{len(gold)} selected, {len(done)} already done",
        flush=True,
    )

    for index, contract in enumerate(gold, 1):
        if contract["filename"] in done:
            continue
        start = time.time()
        pages = load_ocr_pages(contract)
        read_secs = round(time.time() - start, 1)
        result = run_contract(pages, version=version)

        row = {
            "filename": contract["filename"],
            "pipeline": "B",
            "version": version,
            "n_pages": contract["n_pages"],
            "read_secs": read_secs,
            **result,
        }
        with out.open("a", encoding="utf-8") as prediction_file:
            prediction_file.write(json.dumps(row) + "\n")

        error_text = f"ERROR {result['error'][:60]}" if result["error"] else ""
        print(
            f"[{index}/{len(gold)}] {contract['n_pages']:>3} pages | "
            f"read {read_secs}s | llm {result['llm_secs']}s | "
            f"{result['input_mode']} {error_text}",
            flush=True,
        )


if __name__ == "__main__":
    main()
