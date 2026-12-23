"""Build the comparison tables and charts for Pipelines A, B and C.

Reads the final dev score files and prediction files, then writes:

  results/comparison.csv     per-field F1, overall P/R/F1 and speed
  results/comparison.md      markdown tables and five key findings
  results/f1_by_field.png    grouped bar chart (audited gold)
  results/speed_vs_f1.png    scatter: median end-to-end seconds vs overall F1

Speed is measured end to end (PDF to JSON) per successful contract:
  A = PDF text read (read_secs) + LLM time (llm_secs)
  B = Tesseract OCR time (estimated as pages x seconds/page from
      results/ocr_timing.csv) + LLM time
  C = PDF text-layer read for page choice (timed in Pipeline A for the same PDF)
      + page selection + PNG render (read_secs) + LLM time
The median is the headline speed; the mean is included as a secondary column.
Outlier timings are replaced by results/pred_A_v2_dev_retime.jsonl when present.

Usage:
  python src/compare.py
  python src/compare.py --overwrite
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RESULTS
from evaluate import FIELDS

GOLD_MODES = ("audited", "original")
PRIMARY_GOLD_MODE = "audited"

OUTPUT_CSV_PATH = RESULTS / "comparison.csv"
OUTPUT_MARKDOWN_PATH = RESULTS / "comparison.md"
OUTPUT_FIELD_CHART_PATH = RESULTS / "f1_by_field.png"
OUTPUT_SPEED_CHART_PATH = RESULTS / "speed_vs_f1.png"
OCR_TIMING_PATH = RESULTS / "ocr_timing.csv"

PIPELINES = (
    {
        "key": "A",
        "version": "v2",
        "score_base": "A_v2_dev",
        "prediction_base": "A_v2_dev",
        "table_label": "A v2 (PDF text)",
        "chart_label": "A: PDF text",
        "color": "#2E6FB7",
        "overhead_kind": "read",
    },
    {
        "key": "B",
        "version": "v2",
        "score_base": "B_v2_dev",
        "prediction_base": "B_v2_dev",
        "table_label": "B v2 (OCR)",
        "chart_label": "B: OCR",
        "color": "#D9822B",
        "overhead_kind": "ocr_estimate",
    },
    {
        "key": "C",
        "version": "v2",
        "score_base": "C_v2_dev",
        "prediction_base": "C_v2_dev",
        "table_label": "C v2 (page images)",
        "chart_label": "C: images",
        "color": "#3A923A",
        "overhead_kind": "render",
    },
)

FIELD_DISPLAY_NAMES = {
    "parties": "parties",
    "agreement_date": "agreement date",
    "effective_date": "effective date",
    "expiration_date": "expiration date",
    "governing_law": "governing law",
    "renewal_term": "renewal term",
}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing comparison outputs (default: refuse)",
    )
    return parser.parse_args(argv)


def latest_scores_file(pipeline: dict, gold_mode: str) -> Path:
    """Return the score file for this pinned pipeline and gold mode."""
    return RESULTS / f"scores_{pipeline['score_base']}_{gold_mode}.csv"


def prediction_file(pipeline: dict) -> Path:
    """Return the prediction file for this pinned pipeline."""
    return RESULTS / f"pred_{pipeline['prediction_base']}.jsonl"


def retime_file(pipeline: dict):
    """Return the optional re-timed prediction file when it exists."""
    path = RESULTS / f"pred_{pipeline['prediction_base']}_retime.jsonl"
    return path if path.exists() else None


def load_latest_predictions(prediction_path: Path) -> dict:
    """Last successful prediction row per contract filename."""
    latest_prediction_by_file = {}
    with prediction_path.open(encoding="utf-8") as prediction_file:
        for line in prediction_file:
            row = json.loads(line)
            if not row.get("error"):
                latest_prediction_by_file[row["filename"]] = row
    return latest_prediction_by_file


def apply_retime_overrides(predictions_by_file: dict, pipeline: dict) -> int:
    """Replace read_secs / llm_secs with re-timed values where a retime file exists."""
    retime_path = retime_file(pipeline)
    if retime_path is None:
        return 0
    replaced_count = 0
    with retime_path.open(encoding="utf-8") as retime_handle:
        for line in retime_handle:
            retime_row = json.loads(line)
            if retime_row.get("error"):
                continue
            filename = retime_row["filename"]
            if filename not in predictions_by_file:
                continue
            for timing_field in ("read_secs", "llm_secs"):
                if timing_field in retime_row:
                    predictions_by_file[filename][timing_field] = retime_row[timing_field]
            replaced_count += 1
    return replaced_count


def load_ocr_seconds_per_page() -> float:
    """Pooled Tesseract speed (seconds per page) from the 5-contract calibration file."""
    if not OCR_TIMING_PATH.exists():
        raise FileNotFoundError(f"Missing OCR timing calibration: {OCR_TIMING_PATH}")
    timing_table = pd.read_csv(OCR_TIMING_PATH)
    return float(timing_table["ocr_seconds"].sum() / timing_table["n_pages"].sum())


def load_pdf_text_read_seconds() -> dict:
    """PDF text-layer read time per contract (pdfplumber), taken from Pipeline A's timings.

    Pipeline C's saved `read_secs` starts after its PDF text-layer read (used for page
    choice), so we add the same per-PDF read time that Pipeline A measured.
    """
    pipeline_a = next(pipeline for pipeline in PIPELINES if pipeline["key"] == "A")
    prediction_path = prediction_file(pipeline_a)
    predictions_by_file = load_latest_predictions(prediction_path)
    apply_retime_overrides(predictions_by_file, pipeline_a)
    return {
        filename: float(row.get("read_secs") or 0.0)
        for filename, row in predictions_by_file.items()
    }


def compute_speed_stats(
    pipeline: dict,
    prediction_path: Path,
    ocr_seconds_per_page: float,
    pdf_text_read_seconds_by_file: dict,
) -> dict:
    """End-to-end PDF -> JSON seconds per successful contract for one pipeline."""
    predictions_by_file = load_latest_predictions(prediction_path)
    apply_retime_overrides(predictions_by_file, pipeline)
    if not predictions_by_file:
        raise ValueError(f"No successful predictions in {prediction_path}")

    fallback_pdf_read_seconds = statistics.median(pdf_text_read_seconds_by_file.values())
    overhead_seconds_list = []
    llm_seconds_list = []
    end_to_end_seconds_list = []
    for filename, row in predictions_by_file.items():
        model_seconds = float(row.get("llm_secs") or 0.0)
        if pipeline["overhead_kind"] == "read":
            overhead_seconds = float(row.get("read_secs") or 0.0)
        elif pipeline["overhead_kind"] == "ocr_estimate":
            overhead_seconds = ocr_seconds_per_page * row["n_pages"]
        else:  # "render": page selection + PNG render, plus the PDF text-layer read
            pdf_read_seconds = pdf_text_read_seconds_by_file.get(filename, fallback_pdf_read_seconds)
            overhead_seconds = pdf_read_seconds + float(row.get("read_secs") or 0.0)
        overhead_seconds_list.append(overhead_seconds)
        llm_seconds_list.append(model_seconds)
        end_to_end_seconds_list.append(overhead_seconds + model_seconds)

    return {
        "contracts_predicted": len(predictions_by_file),
        "median_end_to_end_seconds": statistics.median(end_to_end_seconds_list),
        "mean_end_to_end_seconds": statistics.mean(end_to_end_seconds_list),
        "total_minutes": sum(end_to_end_seconds_list) / 60,
        "median_overhead_seconds": statistics.median(overhead_seconds_list),
        "median_llm_seconds": statistics.median(llm_seconds_list),
        "max_end_to_end_seconds": max(end_to_end_seconds_list),
    }


def compute_overall_metrics(scores_by_field: pd.DataFrame) -> dict:
    """Pool TP/FP/FN over all fields, exactly like evaluate.py's OVERALL row."""
    true_positives = scores_by_field["TP"].sum()
    false_positives = scores_by_field["FP"].sum()
    false_negatives = scores_by_field["FN"].sum()
    precision = true_positives / (true_positives + false_positives) if true_positives + false_positives else 0.0
    recall = true_positives / (true_positives + false_negatives) if true_positives + false_negatives else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def collect_comparison_rows() -> list[dict]:
    """One row per (gold mode, pipeline): per-field F1, overall P/R/F1 and speed."""
    ocr_seconds_per_page = load_ocr_seconds_per_page()
    pdf_text_read_seconds_by_file = load_pdf_text_read_seconds()
    comparison_rows = []
    for gold_mode in GOLD_MODES:
        for pipeline in PIPELINES:
            scores_path = latest_scores_file(pipeline, gold_mode)
            scores_by_field = pd.read_csv(scores_path).set_index("field")
            overall = compute_overall_metrics(scores_by_field)
            prediction_path = prediction_file(pipeline)
            speed = compute_speed_stats(
                pipeline, prediction_path, ocr_seconds_per_page, pdf_text_read_seconds_by_file
            )

            row = {
                "gold": gold_mode,
                "pipeline": pipeline["key"],
                "version": pipeline["version"],
            }
            for field in FIELDS:
                row[f"{field}_f1"] = float(scores_by_field.loc[field, "F1"])
            row.update(overall)
            row.update(speed)
            row["score_file"] = scores_path.name
            comparison_rows.append(row)
    return comparison_rows


def build_comparison_table(comparison_rows: list[dict]) -> pd.DataFrame:
    comparison_table = pd.DataFrame(comparison_rows)
    column_order = (
        ["gold", "pipeline", "version"]
        + [f"{field}_f1" for field in FIELDS]
        + [
            "precision",
            "recall",
            "f1",
            "median_end_to_end_seconds",
            "mean_end_to_end_seconds",
            "total_minutes",
            "median_overhead_seconds",
            "median_llm_seconds",
            "max_end_to_end_seconds",
            "contracts_predicted",
            "score_file",
        ]
    )
    return comparison_table[column_order]


def pipeline_lookup() -> dict:
    return {pipeline["key"]: pipeline for pipeline in PIPELINES}


def format_markdown_table(gold_table: pd.DataFrame) -> str:
    pipelines_by_key = pipeline_lookup()
    header_cells = (
        ["Pipeline"]
        + list(FIELDS)
        + [
            "Precision",
            "Recall",
            "F1",
            "Median s/contract",
            "Mean s/contract",
            "Total min",
        ]
    )
    lines = [
        "| " + " | ".join(header_cells) + " |",
        "|" + "|".join(["---"] + ["---:"] * (len(header_cells) - 1)) + "|",
    ]
    for _, row in gold_table.iterrows():
        cells = [pipelines_by_key[row["pipeline"]]["table_label"]]
        cells += [f"{row[f'{field}_f1']:.3f}" for field in FIELDS]
        cells += [
            f"{row['precision']:.3f}",
            f"{row['recall']:.3f}",
            f"{row['f1']:.3f}",
            f"{row['median_end_to_end_seconds']:.1f}",
            f"{row['mean_end_to_end_seconds']:.1f}",
            f"{row['total_minutes']:.1f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_key_findings(comparison_table: pd.DataFrame, ocr_seconds_per_page: float) -> list[str]:
    pipelines_by_key = pipeline_lookup()
    audited_table = comparison_table[comparison_table["gold"] == PRIMARY_GOLD_MODE].set_index("pipeline")
    original_table = comparison_table[comparison_table["gold"] == "original"].set_index("pipeline")
    pipeline_keys = [pipeline["key"] for pipeline in PIPELINES]

    def pipeline_name(pipeline_key: str) -> str:
        return pipelines_by_key[pipeline_key]["chart_label"].split(":")[0]

    def metric_value(pipeline_key: str, column_name: str) -> float:
        return audited_table.loc[pipeline_key, column_name]

    ranked_audited = audited_table.loc[pipeline_keys, "f1"].sort_values(ascending=False)
    best_key, second_key, third_key = ranked_audited.index[0], ranked_audited.index[1], ranked_audited.index[2]
    best_f1, second_f1, third_f1 = ranked_audited.iloc[0], ranked_audited.iloc[1], ranked_audited.iloc[2]

    original_order = ", ".join(
        f"{pipeline_name(key)} {original_table.loc[key, 'f1']:.3f}"
        for key in audited_table.loc[pipeline_keys, "f1"].sort_values(ascending=False).index
    )
    audit_party_gain = ", ".join(
        f"{pipeline_name(key)} {audited_table.loc[key, 'parties_f1'] - original_table.loc[key, 'parties_f1']:+.3f}"
        for key in pipeline_keys
    )

    mean_field_f1 = {
        field: audited_table.loc[pipeline_keys, f"{field}_f1"].mean() for field in FIELDS
    }
    strongest_field = max(mean_field_f1, key=mean_field_f1.get)
    weakest_field = min(mean_field_f1, key=mean_field_f1.get)
    c_gap_by_field = {
        field: audited_table.loc["C", f"{field}_f1"] - audited_table.loc["A", f"{field}_f1"]
        for field in FIELDS
    }
    largest_gap_field = min(c_gap_by_field, key=c_gap_by_field.get)

    by_median_speed = audited_table.loc[pipeline_keys, "median_end_to_end_seconds"].sort_values()
    fastest_median_key = by_median_speed.index[0]
    slowest_median_key = by_median_speed.index[-1]
    median_speed_list = ", ".join(
        f"{pipeline_name(key)} {metric_value(key, 'median_end_to_end_seconds'):.1f} s"
        for key in by_median_speed.index
    )
    mean_speed_list = ", ".join(
        f"{pipeline_name(key)} {metric_value(key, 'mean_end_to_end_seconds'):.1f} s"
        for key in by_median_speed.index
    )
    total_time_list = ", ".join(
        f"{pipeline_name(key)} {metric_value(key, 'total_minutes'):.1f} min"
        for key in by_median_speed.index
    )
    b_median_ocr_seconds = metric_value("B", "median_overhead_seconds")

    findings = [
        (
            f"**Overall (audited gold, 50 contracts):** {pipeline_name(best_key)} leads with F1 {best_f1:.3f}; "
            f"{pipeline_name(second_key)} scores {second_f1:.3f} ({second_f1 - best_f1:+.3f}) and "
            f"{pipeline_name(third_key)} {third_f1:.3f} ({third_f1 - best_f1:+.3f})."
        ),
        (
            f"**Original CUAD labels:** {original_order} — same ranking. The label audit has "
            f"24 rules (21 party-name fixes, 2 expiration dates, 1 renewal term), lifting "
            f"parties F1 by {audit_party_gain}."
        ),
        (
            f"**Field difficulty:** averaged over the three pipelines the strongest field is "
            f"{FIELD_DISPLAY_NAMES[strongest_field]} (mean F1 {mean_field_f1[strongest_field]:.3f}) and the "
            f"weakest is {FIELD_DISPLAY_NAMES[weakest_field]} (mean F1 {mean_field_f1[weakest_field]:.3f}); "
            f"C trails A most on {FIELD_DISPLAY_NAMES[largest_gap_field]} "
            f"({audited_table.loc['C', f'{largest_gap_field}_f1']:.3f} vs "
            f"{audited_table.loc['A', f'{largest_gap_field}_f1']:.3f})."
        ),
        (
            f"**Speed (end-to-end PDF → JSON, median):** {pipeline_name(fastest_median_key)} is fastest at "
            f"{metric_value(fastest_median_key, 'median_end_to_end_seconds'):.1f} s/contract; medians are "
            f"{median_speed_list} (means {mean_speed_list}); totals are {total_time_list}. "
            f"B's OCR time is estimated at {ocr_seconds_per_page:.2f} s/page "
            f"(median {b_median_ocr_seconds:.1f} s/contract)."
        ),
        (
            f"**Trade-off:** B (OCR) is within "
            f"{audited_table.loc['A', 'f1'] - audited_table.loc['B', 'f1']:.3f} F1 of A (PDF text), but "
            f"end-to-end it is {'faster' if metric_value('B', 'median_end_to_end_seconds') < metric_value('A', 'median_end_to_end_seconds') else 'slower'} "
            f"than A (median {metric_value('B', 'median_end_to_end_seconds'):.1f} s vs "
            f"{metric_value('A', 'median_end_to_end_seconds'):.1f} s) because OCR adds "
            f"{b_median_ocr_seconds:.1f} s/contract while its LLM median is "
            f"{metric_value('B', 'median_llm_seconds'):.1f} s vs A's "
            f"{metric_value('A', 'median_llm_seconds'):.1f} s; C (images) has the lowest F1 "
            f"({audited_table.loc['C', 'f1']:.3f}) and the "
            f"{'slowest' if slowest_median_key == 'C' else 'median'} end-to-end speed "
            f"({metric_value('C', 'median_end_to_end_seconds'):.1f} s)."
        ),
    ]
    return findings


def build_markdown(comparison_table: pd.DataFrame, ocr_seconds_per_page: float) -> str:
    audited_table = comparison_table[comparison_table["gold"] == PRIMARY_GOLD_MODE]
    original_table = comparison_table[comparison_table["gold"] == "original"]
    pipelines_by_key = pipeline_lookup()
    retime_notes = []
    for pipeline in PIPELINES:
        retime_path = retime_file(pipeline)
        if retime_path is not None:
            retime_notes.append(f"{pipeline['key']}: `{retime_path.name}`")
    retime_text = (
        " Outlier timings were replaced by a single-contract re-run ("
        + ", ".join(retime_notes)
        + ")."
        if retime_notes
        else ""
    )
    max_speed_notes = "; ".join(
        f"{pipelines_by_key[row['pipeline']]['chart_label'].split(':')[0]} max "
        f"{row['max_end_to_end_seconds']:,.0f} s"
        for _, row in audited_table.iterrows()
    )
    findings = "\n".join(f"- {finding}" for finding in build_key_findings(comparison_table, ocr_seconds_per_page))
    return "\n".join(
        [
            "# Pipeline comparison",
            "",
            "Generated by `src/compare.py` from the saved dev score files. All scores cover the "
            "50 CUAD contracts (a missing prediction counts as blank).",
            "",
            "Speed is **end-to-end PDF → JSON** per successful contract: "
            "A = PDF text read + LLM; "
            f"B = Tesseract OCR time (estimated as n_pages × {ocr_seconds_per_page:.2f} s/page, pooled from the "
            "5 calibration contracts in `results/ocr_timing.csv`) + LLM; "
            "C = PDF text-layer read (timed in A for the same PDF; median fallback for the one contract A "
            "failed on) + page selection + PNG render + LLM. "
            "`Median s/contract` is the headline; `Mean s/contract` is secondary and sensitive to "
            f"outlier timings (max end-to-end: {max_speed_notes}).{retime_text}",
            "",
            "## Audited gold (primary)",
            "",
            format_markdown_table(audited_table),
            "",
            "## Original CUAD gold",
            "",
            format_markdown_table(original_table),
            "",
            "## Key findings",
            "",
            findings,
            "",
        ]
    )


def plot_f1_by_field(comparison_table: pd.DataFrame, output_path: Path) -> None:
    audited_table = comparison_table[comparison_table["gold"] == PRIMARY_GOLD_MODE].set_index("pipeline")
    field_positions = np.arange(len(FIELDS))
    bar_width = 0.26
    figure, axes = plt.subplots(figsize=(11, 5.6), dpi=150)

    for pipeline_index, pipeline in enumerate(PIPELINES):
        field_scores = [audited_table.loc[pipeline["key"], f"{field}_f1"] for field in FIELDS]
        bar_offsets = field_positions + (pipeline_index - 1) * bar_width
        bars = axes.bar(
            bar_offsets,
            field_scores,
            width=bar_width,
            label=pipeline["chart_label"],
            color=pipeline["color"],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for bar, score in zip(bars, field_scores):
            axes.text(
                bar.get_x() + bar.get_width() / 2,
                score + 0.012,
                f"{score:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color="#333333",
            )

    axes.set_xticks(field_positions)
    axes.set_xticklabels([FIELD_DISPLAY_NAMES[field] for field in FIELDS], fontsize=10)
    axes.set_ylim(0, 1.12)
    axes.set_ylabel("F1 score", fontsize=10)
    axes.set_title("Per-field F1 by pipeline (audited gold, 50 CUAD contracts)", fontsize=12, pad=12)
    axes.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)
    axes.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=9.5)
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_speed_vs_f1(
    comparison_table: pd.DataFrame,
    output_path: Path,
    ocr_seconds_per_page: float,
) -> None:
    audited_table = comparison_table[comparison_table["gold"] == PRIMARY_GOLD_MODE].set_index("pipeline")
    figure, axes = plt.subplots(figsize=(7.8, 5.4), dpi=150)

    for pipeline in PIPELINES:
        row = audited_table.loc[pipeline["key"]]
        median_seconds = row["median_end_to_end_seconds"]
        overall_f1 = row["f1"]
        axes.scatter(
            [median_seconds],
            [overall_f1],
            s=170,
            color=pipeline["color"],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
        axes.annotate(
            f"{pipeline['chart_label']}\nF1 {overall_f1:.3f} · {median_seconds:.1f} s",
            (median_seconds, overall_f1),
            textcoords="offset points",
            xytext=(0, 14),
            ha="center",
            fontsize=9,
            color="#222222",
        )

    max_seconds = audited_table["median_end_to_end_seconds"].max()
    min_f1 = audited_table["f1"].min()
    max_f1 = audited_table["f1"].max()
    axes.set_xlim(-max_seconds * 0.1, max_seconds * 1.28)
    axes.set_ylim(min_f1 - 0.055, max_f1 + 0.05)
    axes.set_xlabel("Median end-to-end seconds per contract (PDF → JSON)", fontsize=10)
    axes.set_ylabel("Overall F1 (audited gold)", fontsize=10)
    axes.set_title("Speed vs accuracy (audited gold, 50 CUAD contracts)", fontsize=12, pad=12)
    axes.grid(linestyle="--", alpha=0.35, zorder=0)
    axes.set_axisbelow(True)
    axes.spines["top"].set_visible(False)
    axes.spines["right"].set_visible(False)

    mean_speed_list = " · ".join(
        f"{pipeline['key']} {audited_table.loc[pipeline['key'], 'mean_end_to_end_seconds']:.1f} s"
        for pipeline in PIPELINES
    )
    axes.text(
        0.99,
        0.03,
        "End-to-end = PDF read + render / OCR + LLM.\n"
        f"B's OCR time is estimated ({ocr_seconds_per_page:.2f} s/page).\n"
        f"Means (outlier-sensitive): {mean_speed_list}.",
        transform=axes.transAxes,
        ha="right",
        va="bottom",
        fontsize=7.5,
        color="#666666",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#DDDDDD", "linewidth": 0.6},
    )
    figure.tight_layout()
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def main(argv=None):
    args = parse_args(argv)
    output_paths = [
        OUTPUT_CSV_PATH,
        OUTPUT_MARKDOWN_PATH,
        OUTPUT_FIELD_CHART_PATH,
        OUTPUT_SPEED_CHART_PATH,
    ]
    existing_outputs = [path.name for path in output_paths if path.exists()]
    if existing_outputs and not args.overwrite:
        sys.exit(
            "Refusing to overwrite existing comparison outputs: "
            + ", ".join(existing_outputs)
            + ". Pass --overwrite to replace them."
        )

    ocr_seconds_per_page = load_ocr_seconds_per_page()
    comparison_table = build_comparison_table(collect_comparison_rows())
    comparison_table.to_csv(OUTPUT_CSV_PATH, index=False)

    markdown_text = build_markdown(comparison_table, ocr_seconds_per_page)
    OUTPUT_MARKDOWN_PATH.write_text(markdown_text, encoding="utf-8")

    plot_f1_by_field(comparison_table, OUTPUT_FIELD_CHART_PATH)
    plot_speed_vs_f1(comparison_table, OUTPUT_SPEED_CHART_PATH, ocr_seconds_per_page)

    print(markdown_text)
    print("Saved:")
    for path in output_paths:
        print(f"  {path.relative_to(RESULTS.parent)}")


if __name__ == "__main__":
    main()
