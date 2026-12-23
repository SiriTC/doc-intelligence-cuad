"""Build the common-48 score tables for the dev pipeline comparison.

Writes:
  results/scores_common48_A_vs_B_dev_audited.csv
  results/scores_common48_A_vs_B_vs_C_dev_audited.csv

The common-48 set contains the contracts where every compared pipeline
(A_v2, B_v2, C_v2) returned a successful prediction, isolating extraction
quality from pipeline failures. Both original and audited dev gold rows are
included, along with the matching all-50 rows in the three-way table.

Existing output files are not overwritten unless --overwrite is passed.

Usage:
  python src/common_scores.py
  python src/common_scores.py --overwrite
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from config import GOLD_DEV_PATH, RESULTS
from evaluate import (
    FIELDS,
    load_gold,
    load_latest_predictions,
    precision_recall_f1,
    score_predictions,
)

GOLD_MODES = ("original", "audited")
PIPELINES = ("A", "B", "C")
DEV_TAGS = {"A": "A_v2_dev", "B": "B_v2_dev", "C": "C_v2_dev"}
OUTPUT_A_B_PATH = RESULTS / "scores_common48_A_vs_B_dev_audited.csv"
OUTPUT_A_B_C_PATH = RESULTS / "scores_common48_A_vs_B_vs_C_dev_audited.csv"
ROW_ORDER = FIELDS + ["OVERALL"]


def field_metrics(counts):
    """Return per-field plus OVERALL precision, recall and F1."""
    by_field = counts.groupby("field")[["tp", "fp", "fn"]].apply(
        precision_recall_f1
    )
    overall = precision_recall_f1(counts)
    table = pd.concat([by_field, overall.to_frame("OVERALL").T])
    return table.reindex(ROW_ORDER)


def _subset(counts, filenames):
    """Keep score rows for the selected contracts."""
    return counts[counts["filename"].isin(filenames)]


def build_tables():
    """Return (two-way table, three-way table) built from saved dev predictions."""
    predictions = {
        key: load_latest_predictions(tag) for key, tag in DEV_TAGS.items()
    }
    common_files = set.intersection(
        *(set(prediction) for prediction in predictions.values())
    )

    ab_rows, abc_rows = [], []
    for gold_mode in GOLD_MODES:
        gold = load_gold(GOLD_DEV_PATH, gold_mode)
        counts = {
            key: score_predictions(gold, predictions[key])[0]
            for key in PIPELINES
        }

        for set_name, filenames in (
            ("all50", set(gold)),
            ("common48", common_files),
        ):
            metrics = {
                key: field_metrics(_subset(counts[key], filenames))
                for key in PIPELINES
            }
            contracts = len(filenames)

            for field in ROW_ORDER:
                row = {
                    "gold": gold_mode,
                    "field": field,
                    "contracts": contracts,
                }
                for key in PIPELINES:
                    for metric, column in (
                        ("precision", "precision"),
                        ("recall", "recall"),
                        ("F1", "F1"),
                    ):
                        row[f"{key}_{metric}"] = metrics[key].loc[field, column]
                ab = {
                    **row,
                    "A_minus_B_F1": round(row["A_F1"] - row["B_F1"], 3),
                }
                abc = {
                    **row,
                    "C_minus_A_F1": round(row["C_F1"] - row["A_F1"], 3),
                }
                if set_name == "common48":
                    ab_rows.append(ab)
                abc_rows.append({"gold": gold_mode, "set": set_name, **abc})

    ab_table = pd.DataFrame(ab_rows)[
        [
            "gold",
            "field",
            "contracts",
            "A_precision",
            "A_recall",
            "A_F1",
            "B_precision",
            "B_recall",
            "B_F1",
            "A_minus_B_F1",
        ]
    ]
    abc_table = pd.DataFrame(abc_rows)[
        [
            "gold",
            "set",
            "field",
            "contracts",
            "A_precision",
            "A_recall",
            "A_F1",
            "B_precision",
            "B_recall",
            "B_F1",
            "C_precision",
            "C_recall",
            "C_F1",
            "C_minus_A_F1",
        ]
    ]
    return ab_table, abc_table


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace existing common-48 score tables",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    outputs = [OUTPUT_A_B_PATH, OUTPUT_A_B_C_PATH]
    existing = [path.name for path in outputs if path.exists()]
    if existing and not args.overwrite:
        sys.exit(
            f"Refusing to overwrite {' / '.join(existing)}. "
            "Pass --overwrite to regenerate them."
        )

    ab_table, abc_table = build_tables()
    ab_table.to_csv(OUTPUT_A_B_PATH, index=False)
    abc_table.to_csv(OUTPUT_A_B_C_PATH, index=False)
    print(
        f"Saved {OUTPUT_A_B_PATH.name} ({len(ab_table)} rows) and "
        f"{OUTPUT_A_B_C_PATH.name} ({len(abc_table)} rows) in results/"
    )


if __name__ == "__main__":
    main()
