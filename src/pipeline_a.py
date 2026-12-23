"""Pipeline A: PDF text layer -> local LLM.

Usage:
  python src/pipeline_a.py                         # 50 dev contracts, v3 -> results/pred_A_v3_dev.jsonl
  python src/pipeline_a.py 3                       # first 3 contracts
  python src/pipeline_a.py Virtual Airspan         # contract filenames containing these words
  python src/pipeline_a.py --version v2            # reproduce the A_v2 baseline
  python src/pipeline_a.py --gold results/gold_test.json --version v3
                                                   # held-out test set -> results/pred_A_v3_test.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

import pdfplumber

from config import GOLD_DEV_PATH, RESULTS, ROOT, VERSION
from extract import JSON_RETRIES, extract_from_text
from page_select import join_pages, select_pages_v2, select_pages_v3
from schema import PROMPTS

# Fallback ladder used when the full contract exceeds the model context window.
PAGE_FALLBACK_STEPS = [None, 4, 2, 0]

# version -> (system prompt, page selector, JSON retries)
VERSION_OPTIONS = {
    "v2": (PROMPTS["v2"], select_pages_v2, 0),
    "v3": (PROMPTS["v3"], select_pages_v3, JSON_RETRIES),
}


def pdf_pages(pdf_path):
    """Return the PDF text layer as a list of page strings."""
    with pdfplumber.open(pdf_path) as pdf:
        return [page.extract_text() or "" for page in pdf.pages]


def run_contract(pages, version=None):
    """Run the fallback ladder over page text and return one prediction result."""
    version = version or VERSION
    prompt, page_selector, json_retries = VERSION_OPTIONS[version]
    for max_extra in PAGE_FALLBACK_STEPS:
        if max_extra is None:
            selected = list(range(len(pages)))
            text = "\n".join(pages)
            input_mode = "full"
        else:
            selected = page_selector(pages, max_extra=max_extra)
            text = join_pages(pages, selected)
            input_mode = f"selected_{max_extra}"

        result = extract_from_text(text, prompt=prompt, json_retries=json_retries)
        pages_sent = [index + 1 for index in selected]
        if result["error"] and "context length" in result["error"]:
            continue

        return {**result, "input_mode": input_mode, "pages_sent": pages_sent}

    return {**result, "input_mode": "failed", "pages_sent": pages_sent}


def resolve_gold_path(value):
    """Resolve a gold JSON argument relative to the project root when needed."""
    path = Path(value)
    if path.is_absolute():
        return path
    candidate = ROOT / path
    return candidate if candidate.exists() else path


def gold_split(gold_path):
    """Return 'dev' for the development gold file and the split suffix otherwise."""
    if gold_path.resolve() == GOLD_DEV_PATH.resolve():
        return "dev"
    stem = Path(gold_path).stem
    return stem[len("gold_"):] if stem.startswith("gold_") else stem


def resolve_prediction_path(pipeline_key, version, gold_path, output_value=None):
    """Return the prediction file path for a pipeline, version and gold set."""
    if output_value is None:
        return RESULTS / f"pred_{pipeline_key}_{version}_{gold_split(gold_path)}.jsonl"
    path = Path(output_value)
    if path.is_absolute():
        return path
    return RESULTS / path if path.parent == Path(".") else ROOT / path


def add_pipeline_arguments(parser):
    """Add the shared command-line options for Pipelines A, B and C."""
    parser.add_argument("only", nargs="*", help="optional contract limit and/or filename words")
    parser.add_argument(
        "--version",
        default=VERSION,
        choices=sorted(VERSION_OPTIONS),
        help="prompt and page-selection version (default: config.VERSION)",
    )
    parser.add_argument(
        "--gold",
        default=None,
        help="gold JSON file (default: results/gold_dev.json)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "output .jsonl (default: results/pred_<pipeline>_<version>_<split>.jsonl)"
        ),
    )
    return parser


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
    allowed = {contract["filename"] for contract in all_gold}
    out = resolve_prediction_path("A", version, gold_path, args.out)

    if out.exists():
        existing = [json.loads(line) for line in out.open(encoding="utf-8")]
        stray = [row["filename"] for row in existing if row["filename"] not in allowed]
        if stray:
            sys.exit(
                f"Refusing to append to {out.name}: it has {len(stray)} row(s) not in "
                f"{gold_path.name} (e.g. {stray[0][:60]}). Use a new --out file."
            )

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
        f"Pipeline A | version {version} | gold {gold_path.name} | out {out.name} | "
        f"{len(gold)} selected, {len(done)} already done",
        flush=True,
    )

    for index, contract in enumerate(gold, 1):
        if contract["filename"] in done:
            continue
        start = time.time()
        pages = pdf_pages(ROOT / contract["pdf_path"])
        read_secs = round(time.time() - start, 1)

        result = run_contract(pages, version=version)
        row = {
            "filename": contract["filename"],
            "pipeline": "A",
            "version": version,
            "n_pages": contract["n_pages"],
            "read_secs": read_secs,
            **result,
        }
        with out.open("a", encoding="utf-8") as prediction_file:
            prediction_file.write(json.dumps(row) + "\n")

        flags = []
        if result.get("truncated"):
            flags.append("TRUNCATED")
        if result.get("json_retries_used"):
            flags.append("RETRIED")
        error_text = f"ERROR {result['error'][:60]}" if result["error"] else ""
        print(
            f"[{index}/{len(gold)}] {contract['n_pages']:>3} pages | "
            f"read {read_secs}s | llm {result['llm_secs']}s | "
            f"{result['input_mode']} {' '.join(flags)} {error_text}",
            flush=True,
        )


if __name__ == "__main__":
    main()
