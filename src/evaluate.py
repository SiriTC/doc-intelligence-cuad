"""Score pipeline predictions against the gold answer key.

Usage:
  python src/evaluate.py A_v3_dev audited --gold audited
  python src/evaluate.py A_v3_dev original
  python src/evaluate.py A_v3_test original --gold-file results/gold_test.json
  python src/evaluate.py --paired A_v2_dev A_v3_dev --gold audited
  python src/evaluate.py --paired A_v2_test A_v3_test --gold-file results/gold_test.json

The first positional argument is a prediction tag: the script reads
results/pred_<tag>.jsonl. The second is the output tag.

Writes:
  results/scores_<tag>_<output_tag>.csv
  results/errors_<tag>_<output_tag>.csv
  results/bootstrap_<tag>_<output_tag>.csv

`--gold audited` applies results/gold_audit_rules.json to results/gold_dev.json
in memory only. Existing result files are never overwritten.
"""

import argparse
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

from config import AUDIT_RULES_PATH, GOLD_DEV_PATH, RESULTS, ROOT
from normalise import (
    normalise_date,
    normalise_governing_law,
    normalise_party_names,
    normalise_prediction,
)

FIELDS = [
    "parties",
    "agreement_date",
    "effective_date",
    "expiration_date",
    "governing_law",
    "renewal_term",
]
DATE_FIELDS = {"agreement_date", "effective_date", "expiration_date"}
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

BOOT_N = 1000  # bootstrap resamples (contracts drawn with replacement)
BOOT_SEED = 0  # fixed seed for reproducible intervals
BOOT_ALPHA = 0.05  # 95% percentile interval


def canonical_name_text(value):
    """Lowercase a name and remove legal suffixes and punctuation."""
    text = re.sub(r"[^a-z0-9 ]", " ", str(value).lower())
    text = re.sub(
        r"\b(inc|llc|ltd|lp|llp|corp|corporation|co|company|limited|the)\b",
        " ",
        text,
    )
    return " ".join(text.split())


def names_match(first, second, threshold=0.85):
    """Return True when two cleaned party names are at least 85% similar."""
    return (
        SequenceMatcher(
            None, canonical_name_text(first), canonical_name_text(second)
        ).ratio()
        >= threshold
    )


def canonical_term(value):
    """Reduce a renewal-term phrase to '<number> <unit>', e.g. '1 year'."""
    text = re.sub(r"[-–—]", " ", str(value).lower())
    for word, number in NUMBER_WORDS.items():
        text = re.sub(rf"\b{word}\b", str(number), text)
    match = re.search(r"(\d+)\s*\)?\s*(year|month|day)", text)
    return f"{match.group(1)} {match.group(2)}" if match else None


def values_match(field, predicted, gold):
    """Compare a predicted scalar field with its gold value."""
    if field in DATE_FIELDS:
        return normalise_date(predicted) == normalise_date(gold)
    if field == "governing_law":
        return names_match(
            normalise_governing_law(predicted) or "",
            normalise_governing_law(gold) or "",
        )
    if field == "renewal_term":
        predicted_key, gold_key = canonical_term(predicted), canonical_term(gold)
        return (
            predicted_key == gold_key
            if (predicted_key and gold_key)
            else names_match(predicted, gold, 0.7)
        )
    return predicted == gold


def score_party_list(predicted, gold):
    """Greedy one-to-one fuzzy matching of predicted and gold party names."""
    unmatched, true_positives = list(predicted), 0
    for gold_party in gold:
        hit = next(
            (party for party in unmatched if names_match(party, gold_party)), None
        )
        if hit is not None:
            true_positives += 1
            unmatched.remove(hit)
    return true_positives, len(predicted) - true_positives, len(gold) - true_positives


def precision_recall_f1(counts):
    """Compute micro precision, recall and F1 from summed TP/FP/FN counts."""
    true_positives = counts["tp"].sum()
    false_positives = counts["fp"].sum()
    false_negatives = counts["fn"].sum()
    precision = (
        true_positives / (true_positives + false_positives)
        if true_positives + false_positives
        else 0
    )
    recall = (
        true_positives / (true_positives + false_negatives)
        if true_positives + false_negatives
        else 0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )
    return pd.Series(
        {
            "TP": true_positives,
            "FP": false_positives,
            "FN": false_negatives,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "F1": round(f1, 3),
        }
    )


def apply_gold_audit_rules(gold, rules_path=AUDIT_RULES_PATH):
    """Apply label-audit rules in memory; gold_dev.json on disk is never changed."""
    rules = json.loads(Path(rules_path).read_text(encoding="utf-8"))
    by_filename = {contract["filename"]: contract for contract in gold}
    for rule in rules:
        contract = by_filename.get(rule["filename"])
        if contract is None:
            raise ValueError(
                f"gold audit rules: filename not found: {rule['filename']}"
            )
        field, old, new = rule["field"], rule["old"], rule["new"]
        if field == "parties":
            entries = contract.get("parties") or []
            if old not in entries:
                raise ValueError(
                    f"gold audit rules: party {old!r} not found in {rule['filename']}"
                )
            if new is None:
                contract["parties"] = [party for party in entries if party != old]
            else:
                contract["parties"] = [
                    new if party == old else party for party in entries
                ]
        else:
            if contract.get(field) != old:
                raise ValueError(
                    f"gold audit rules: {field} mismatch for {rule['filename']}"
                )
            contract[field] = new
    return gold


def load_gold(gold_path, gold_mode):
    """Load gold contracts, optionally applying the label-audit rules."""
    gold_list = json.loads(Path(gold_path).read_text(encoding="utf-8"))
    if gold_mode == "audited":
        gold_list = apply_gold_audit_rules(gold_list)
    return {contract["filename"]: contract for contract in gold_list}


def load_latest_predictions(pipeline):
    """Return the last successful prediction row per contract filename."""
    latest = {}
    prediction_path = RESULTS / f"pred_{pipeline}.jsonl"
    for line in prediction_path.open(encoding="utf-8"):
        row = json.loads(line)
        if not row.get("error"):
            latest[row["filename"]] = row
    return latest


def score_predictions(gold, latest):
    """Build per-contract, per-field TP/FP/FN rows and matching error rows."""
    rows, errors = [], []
    for filename, gold_contract in gold.items():
        row = latest.get(filename)
        if row:
            # Re-apply current normalisation rules to the saved raw model output.
            prediction = (
                normalise_prediction(row["raw"]) if row.get("raw") else row["pred"]
            )
        else:
            prediction = {field: None for field in FIELDS}
        input_mode = row.get("input_mode", "full") if row else "failed"

        for field in FIELDS:
            if field == "parties":
                true_positives, false_positives, false_negatives = score_party_list(
                    normalise_party_names(prediction.get("parties") or []),
                    normalise_party_names(gold_contract["parties"]),
                )
            else:
                predicted_value = prediction.get(field)
                gold_value = gold_contract[field]
                if (
                    predicted_value
                    and gold_value
                    and values_match(field, predicted_value, gold_value)
                ):
                    true_positives, false_positives, false_negatives = 1, 0, 0
                else:
                    true_positives = 0
                    false_positives = int(bool(predicted_value))
                    false_negatives = int(bool(gold_value))
            rows.append(
                {
                    "filename": filename,
                    "field": field,
                    "input_mode": input_mode,
                    "tp": true_positives,
                    "fp": false_positives,
                    "fn": false_negatives,
                }
            )
            if false_positives or false_negatives:
                errors.append(
                    {
                        "filename": filename,
                        "field": field,
                        "input_mode": input_mode,
                        "pred": prediction.get(field),
                        "gold": gold_contract[field],
                    }
                )
    return pd.DataFrame(rows), errors


def _contract_field_arrays(counts_frame):
    """Return contract names, field names and TP/FP/FN matrices."""
    contracts = list(dict.fromkeys(counts_frame["filename"]))
    fields = list(FIELDS)

    def matrix(column):
        return (
            counts_frame.pivot(index="filename", columns="field", values=column)
            .reindex(index=contracts, columns=fields)
            .fillna(0)
            .to_numpy(float)
        )

    return contracts, fields, matrix("tp"), matrix("fp"), matrix("fn")


def _f1_from_counts(true_positives, false_positives, false_negatives):
    """Micro F1 = 2TP / (2TP + FP + FN), or zero when the denominator is zero."""
    denominator = 2 * true_positives + false_positives + false_negatives
    return np.divide(
        2 * true_positives,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )


def _percentile_interval(samples, alpha=BOOT_ALPHA):
    """Return the percentile confidence interval for bootstrap samples."""
    low, high = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def bootstrap_f1_intervals(
    counts_frame, n_boot=BOOT_N, seed=BOOT_SEED, alpha=BOOT_ALPHA
):
    """Return 95% percentile bootstrap intervals for overall and per-field F1.

    Contracts are resampled with replacement so all fields of a contract stay
    together. F1 is recomputed on each resampled set; the 2.5th and 97.5th
    percentiles form the interval. Returns rows indexed by field plus OVERALL.
    """
    contracts, fields, tp, fp, fn = _contract_field_arrays(counts_frame)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(contracts), size=(n_boot, len(contracts)))
    tp_draws, fp_draws, fn_draws = (
        tp[indices].sum(axis=1),
        fp[indices].sum(axis=1),
        fn[indices].sum(axis=1),
    )
    f1_draws = _f1_from_counts(tp_draws, fp_draws, fn_draws)

    rows = []
    for column, field in enumerate(fields):
        low, high = _percentile_interval(f1_draws[:, column], alpha)
        rows.append(
            {
                "field": field,
                "TP": tp[:, column].sum(),
                "FP": fp[:, column].sum(),
                "FN": fn[:, column].sum(),
                "F1": float(
                    _f1_from_counts(
                        tp[:, column].sum(),
                        fp[:, column].sum(),
                        fn[:, column].sum(),
                    )
                ),
                "ci_low": low,
                "ci_high": high,
            }
        )
    overall_draws = _f1_from_counts(
        tp_draws.sum(axis=1), fp_draws.sum(axis=1), fn_draws.sum(axis=1)
    )
    low, high = _percentile_interval(overall_draws, alpha)
    rows.append(
        {
            "field": "OVERALL",
            "TP": tp.sum(),
            "FP": fp.sum(),
            "FN": fn.sum(),
            "F1": float(_f1_from_counts(tp.sum(), fp.sum(), fn.sum())),
            "ci_low": low,
            "ci_high": high,
        }
    )
    return pd.DataFrame(rows).set_index("field").round(3)


def paired_bootstrap_delta_intervals(
    counts_a, counts_b, n_boot=BOOT_N, seed=BOOT_SEED, alpha=BOOT_ALPHA
):
    """Return paired bootstrap intervals for F1(B) - F1(A).

    Both frames must use the same gold contracts. Each draw resamples contracts
    once with replacement and applies that same draw to both pipelines, so the
    contract-by-contract difference is measured directly.
    """
    contracts_a, fields, tp_a, fp_a, fn_a = _contract_field_arrays(counts_a)
    contracts_b, fields_b, tp_b, fp_b, fn_b = _contract_field_arrays(counts_b)
    if contracts_a != contracts_b or fields_b != fields:
        raise ValueError(
            "paired bootstrap needs the same contracts and fields in both predictions"
        )
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(contracts_a), size=(n_boot, len(contracts_a))
    )

    def draws(tp, fp, fn):
        tp_draws = tp[indices].sum(axis=1)
        fp_draws = fp[indices].sum(axis=1)
        fn_draws = fn[indices].sum(axis=1)
        return (
            _f1_from_counts(tp_draws, fp_draws, fn_draws),
            _f1_from_counts(
                tp_draws.sum(axis=1), fp_draws.sum(axis=1), fn_draws.sum(axis=1)
            ),
        )

    f1_a, overall_a = draws(tp_a, fp_a, fn_a)
    f1_b, overall_b = draws(tp_b, fp_b, fn_b)

    def make_row(
        label, tp_1, fp_1, fn_1, tp_2, fp_2, fn_2, differences
    ):
        f1_first = float(_f1_from_counts(tp_1, fp_1, fn_1))
        f1_second = float(_f1_from_counts(tp_2, fp_2, fn_2))
        low, high = _percentile_interval(differences, alpha)
        return {
            "field": label,
            "F1_A": f1_first,
            "F1_B": f1_second,
            "delta": f1_second - f1_first,
            "ci_low": low,
            "ci_high": high,
        }

    rows = [
        make_row(
            field,
            tp_a[:, column].sum(),
            fp_a[:, column].sum(),
            fn_a[:, column].sum(),
            tp_b[:, column].sum(),
            fp_b[:, column].sum(),
            fn_b[:, column].sum(),
            f1_b[:, column] - f1_a[:, column],
        )
        for column, field in enumerate(fields)
    ]
    rows.append(
        make_row(
            "OVERALL",
            tp_a.sum(),
            fp_a.sum(),
            fn_a.sum(),
            tp_b.sum(),
            fp_b.sum(),
            fn_b.sum(),
            overall_b - overall_a,
        )
    )
    return pd.DataFrame(rows).set_index("field").round(3)


def paired_bootstrap_path(tag_a, tag_b):
    """Return results/bootstrap_delta_<tag_a>_vs_<tag_b>.csv."""
    return RESULTS / f"bootstrap_delta_{tag_a}_vs_{tag_b}.csv"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "pipeline",
        nargs="?",
        default="A",
        help="prediction tag: reads results/pred_<pipeline>.jsonl (e.g. A_v3_dev)",
    )
    parser.add_argument("tag", nargs="?", default=None, help="output file tag")
    parser.add_argument(
        "--gold",
        choices=["original", "audited"],
        default="original",
        help="gold labels to score against (default: original)",
    )
    parser.add_argument(
        "--gold-file",
        default=None,
        help="gold JSON to score against (default: results/gold_dev.json)",
    )
    parser.add_argument(
        "--bootstrap-only",
        action="store_true",
        help="write only bootstrap_<base>.csv for an existing prediction tag",
    )
    parser.add_argument(
        "--paired",
        nargs=2,
        metavar=("TAG_A", "TAG_B"),
        default=None,
        help="paired bootstrap of F1(TAG_B) - F1(TAG_A) on the same gold",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    pipeline, tag, gold_mode = args.pipeline, args.tag, args.gold
    gold_path = GOLD_DEV_PATH
    if args.gold_file:
        gold_path = Path(args.gold_file)
        if not gold_path.is_absolute():
            candidate = ROOT / gold_path
            gold_path = candidate if candidate.exists() else gold_path
        if not gold_path.exists():
            sys.exit(f"Gold file not found: {gold_path}")
    if gold_mode == "audited" and gold_path.resolve() != GOLD_DEV_PATH.resolve():
        sys.exit(
            "--gold audited applies results/gold_audit_rules.json to "
            "results/gold_dev.json only; score other gold files with --gold original."
        )
    gold = load_gold(gold_path, gold_mode)

    if args.paired:
        tag_a, tag_b = args.paired
        output_path = paired_bootstrap_path(tag_a, tag_b)
        if output_path.exists():
            sys.exit(
                f"Refusing to overwrite {output_path.name}. "
                "Use new prediction tags for a new comparison."
            )
        counts_a, _ = score_predictions(gold, load_latest_predictions(tag_a))
        counts_b, _ = score_predictions(gold, load_latest_predictions(tag_b))
        table = paired_bootstrap_delta_intervals(counts_a, counts_b)
        print(
            f"\n=== Paired bootstrap | A={tag_a}  B={tag_b} | "
            f"gold={gold_mode} ({gold_path.name}) | "
            f"{counts_a['filename'].nunique()}/{len(gold)} contracts ===\n"
        )
        print(
            f"F1(B) - F1(A), same {BOOT_N} contract resamples for both pipelines "
            f"(seed {BOOT_SEED}, 95% percentile CI):\n"
        )
        print(table.to_string())
        overall = table.loc["OVERALL"]
        print(
            f"\nOVERALL  F1({tag_a}) {overall.F1_A:.3f}  F1({tag_b}) {overall.F1_B:.3f}  "
            f"delta {overall.delta:+.3f}  "
            f"95% CI [{overall.ci_low:+.3f}, {overall.ci_high:+.3f}]"
        )
        table.to_csv(output_path)
        print(f"\nSaved {output_path.name} in results/")
        return

    latest = load_latest_predictions(pipeline)
    counts, errors = score_predictions(gold, latest)
    columns = ["tp", "fp", "fn"]
    by_field = counts.groupby("field")[columns].apply(precision_recall_f1)
    by_mode = counts.groupby("input_mode")[columns].apply(precision_recall_f1)
    overall = precision_recall_f1(counts)
    seconds = [row["llm_secs"] for row in latest.values()]

    base = f"{pipeline}_{tag}" if tag else pipeline
    scores_path = RESULTS / f"scores_{base}.csv"
    errors_path = RESULTS / f"errors_{base}.csv"
    bootstrap_path = RESULTS / f"bootstrap_{base}.csv"
    guard = (
        [bootstrap_path]
        if args.bootstrap_only
        else [scores_path, errors_path, bootstrap_path]
    )
    existing = [path.name for path in guard if path.exists()]
    if existing:
        sys.exit(
            f"Refusing to overwrite {' / '.join(existing)}. Use a new tag, or "
            "--bootstrap-only to add just the bootstrap file for an existing score run."
        )

    print(
        f"\n=== Pipeline {pipeline} | gold={gold_mode} ({gold_path.name}): "
        f"{len(latest)}/{len(gold)} contracts predicted ===\n"
    )
    print(by_field.to_string(), "\n")
    print("By input mode:\n", by_mode.to_string(), "\n")
    print(
        f"OVERALL  precision {overall.precision}  recall {overall.recall}  "
        f"F1 {overall.F1}"
    )
    print(
        f"Speed    avg {sum(seconds) / len(seconds):.1f}s per contract, "
        f"total {sum(seconds) / 60:.1f} min"
    )

    bootstrap_table = bootstrap_f1_intervals(counts)
    print(
        f"\nBootstrap 95% CI: {BOOT_N} resamples of {counts['filename'].nunique()} "
        f"contracts with replacement, seed {BOOT_SEED} (percentile interval):"
    )
    print(bootstrap_table[["F1", "ci_low", "ci_high"]].to_string())
    print(
        f"OVERALL  F1 {overall.F1}  95% CI "
        f"[{bootstrap_table.loc['OVERALL', 'ci_low']:.3f}, "
        f"{bootstrap_table.loc['OVERALL', 'ci_high']:.3f}]"
    )

    if not args.bootstrap_only:
        by_field.to_csv(scores_path)
        pd.DataFrame(errors).to_csv(errors_path, index=False)
        print(
            f"\nSaved {scores_path.name}, {errors_path.name} ({len(errors)} errors) "
            f"and {bootstrap_path.name} in results/"
        )
    else:
        print(
            f"\nSaved {bootstrap_path.name} in results/ "
            "(existing scores and errors left untouched)"
        )
    bootstrap_table.to_csv(bootstrap_path)


if __name__ == "__main__":
    main()
