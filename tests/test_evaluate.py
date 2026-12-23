import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import evaluate


def _frame(per_contract):
    rows = []
    for index, fields in enumerate(per_contract):
        for field, (tp, fp, fn) in fields.items():
            rows.append(
                {
                    "filename": f"c{index:02d}",
                    "field": field,
                    "input_mode": "full",
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                }
            )
    return pd.DataFrame(rows)


def _perfect(index):
    return {field: (1, 0, 0) for field in evaluate.FIELDS}


def _mixed(index):
    good = index % 2 == 0
    out = {
        field: ((1, 0, 0) if good else (0, 1, 0)) for field in evaluate.FIELDS
    }
    out["parties"] = (2, 0, 1) if good else (1, 2, 0)
    return out


def test_bootstrap_defaults_are_1000_resamples_seed_0():
    assert evaluate.BOOT_N == 1000
    assert evaluate.BOOT_SEED == 0
    assert evaluate.BOOT_ALPHA == 0.05


def test_bootstrap_perfect_scores_have_interval_at_one():
    table = evaluate.bootstrap_f1_intervals(
        _frame([_perfect(i) for i in range(6)])
    )
    assert list(table.index) == evaluate.FIELDS + ["OVERALL"]
    assert (table["F1"] == 1).all()
    assert (table["ci_low"] == 1).all()
    assert (table["ci_high"] == 1).all()


def test_bootstrap_point_estimates_match_existing_scores():
    df = _frame([_mixed(i) for i in range(8)])
    table = evaluate.bootstrap_f1_intervals(df)
    by_field = df.groupby("field")[["tp", "fp", "fn"]].apply(
        evaluate.precision_recall_f1
    )
    for field in evaluate.FIELDS:
        assert table.loc[field, "F1"] == pytest.approx(by_field.loc[field, "F1"])
    assert table.loc["OVERALL", "F1"] == pytest.approx(
        evaluate.precision_recall_f1(df)["F1"]
    )


def test_bootstrap_is_reproducible_with_same_seed():
    df = _frame([_mixed(i) for i in range(8)])
    assert evaluate.bootstrap_f1_intervals(
        df, n_boot=100, seed=0
    ).equals(evaluate.bootstrap_f1_intervals(df, n_boot=100, seed=0))


def test_bootstrap_matches_manual_contract_resampling():
    n, n_boot = 8, 40
    df = _frame([_mixed(i) for i in range(n)])
    table = evaluate.bootstrap_f1_intervals(df, n_boot=n_boot, seed=0)
    contracts = [f"c{i:02d}" for i in range(n)]
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(n_boot, n))

    def manual(tp, fp, fn):
        denom = 2 * tp + fp + fn
        return 2 * tp / denom if denom else 0.0

    for field in evaluate.FIELDS:
        sub = df[df["field"] == field].set_index("filename").loc[contracts]
        tp, fp, fn = sub["tp"].to_numpy(), sub["fp"].to_numpy(), sub["fn"].to_numpy()
        f1s = [manual(tp[d].sum(), fp[d].sum(), fn[d].sum()) for d in idx]
        lo, hi = np.percentile(f1s, [2.5, 97.5])
        assert table.loc[field, "ci_low"] == pytest.approx(lo, abs=0.0006)
        assert table.loc[field, "ci_high"] == pytest.approx(hi, abs=0.0006)

    all_f1s = []
    for d in idx:
        draw = df.set_index(["filename", "field"]).loc[
            [(contracts[j], f) for j in d for f in evaluate.FIELDS]
        ]
        all_f1s.append(
            manual(draw["tp"].sum(), draw["fp"].sum(), draw["fn"].sum())
        )
    lo, hi = np.percentile(all_f1s, [2.5, 97.5])
    assert table.loc["OVERALL", "ci_low"] == pytest.approx(lo, abs=0.0006)
    assert table.loc["OVERALL", "ci_high"] == pytest.approx(hi, abs=0.0006)


def test_paired_bootstrap_of_identical_pipelines_is_zero():
    df = _frame([_mixed(i) for i in range(8)])
    table = evaluate.paired_bootstrap_delta_intervals(df, df, n_boot=100)
    assert (table["delta"] == 0).all()
    assert (table["ci_low"] == 0).all()
    assert (table["ci_high"] == 0).all()
    assert list(table.index) == evaluate.FIELDS + ["OVERALL"]


def test_paired_bootstrap_uses_same_draws_and_is_antisymmetric():
    df_a = _frame([_mixed(i) for i in range(8)])
    per_b = []
    for index in range(8):
        fields = _mixed(index)
        if index % 2 == 0:
            fields["expiration_date"] = (1, 0, 0)
        else:
            fields["parties"] = (0, 1, 0)
        per_b.append(fields)
    df_b = _frame(per_b)
    n_boot = 40
    ab = evaluate.paired_bootstrap_delta_intervals(df_a, df_b, n_boot=n_boot, seed=0)
    ba = evaluate.paired_bootstrap_delta_intervals(df_b, df_a, n_boot=n_boot, seed=0)

    for row in evaluate.FIELDS + ["OVERALL"]:
        assert ab.loc[row, "delta"] == pytest.approx(-ba.loc[row, "delta"], abs=1e-3)
        assert ab.loc[row, "ci_low"] == pytest.approx(-ba.loc[row, "ci_high"], abs=1e-3)
        assert ab.loc[row, "ci_high"] == pytest.approx(-ba.loc[row, "ci_low"], abs=1e-3)
        assert (
            ab.loc[row, "ci_low"] <= ab.loc[row, "delta"] + 0.001
            or ab.loc[row, "delta"] <= ab.loc[row, "ci_high"] + 0.001
        )

    n = 8
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(n_boot, n))
    arrays = {
        "a": df_a.set_index(["filename", "field"]),
        "b": df_b.set_index(["filename", "field"]),
    }

    def f1_for(tag, draw):
        rows = arrays[tag].loc[
            [(f"c{j:02d}", f) for j in draw for f in evaluate.FIELDS]
        ]
        tp, fp, fn = rows["tp"].sum(), rows["fp"].sum(), rows["fn"].sum()
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0

    diffs = [f1_for("b", d) - f1_for("a", d) for d in idx]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    assert ab.loc["OVERALL", "ci_low"] == pytest.approx(lo, abs=0.0006)
    assert ab.loc["OVERALL", "ci_high"] == pytest.approx(hi, abs=0.0006)
    point = f1_for("b", range(n)) - f1_for("a", range(n))
    assert ab.loc["OVERALL", "delta"] == pytest.approx(point, abs=0.0006)


def test_paired_bootstrap_rejects_different_contract_sets():
    df_a = _frame([_mixed(i) for i in range(4)])
    df_b = _frame([_mixed(i) for i in range(4)])
    df_b.loc[df_b["filename"] == "c00", "filename"] = "other"
    with pytest.raises(ValueError):
        evaluate.paired_bootstrap_delta_intervals(df_a, df_b, n_boot=10)


def test_paired_bootstrap_path_includes_both_tags():
    assert (
        evaluate.paired_bootstrap_path("A_v2_dev", "A_v3_dev").name
        == "bootstrap_delta_A_v2_dev_vs_A_v3_dev.csv"
    )
    assert evaluate.parse_args(["A_v2_dev", "audited"]).tag == "audited"
    assert evaluate.parse_args(["--paired", "A_v2_dev", "A_v3_dev"]).paired == [
        "A_v2_dev",
        "A_v3_dev",
    ]
