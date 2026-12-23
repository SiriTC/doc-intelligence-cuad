# Results index

This folder contains the final valid result set. Superseded experiments were moved to the local `archive/` folder (gitignored) rather than kept alongside these files. Every score uses **50 contracts** in its split; a contract with no prediction is scored as blank.

## Gold files

| File | Contents |
|---|---|
| `gold_dev.json` | 50 dev contracts with original CUAD labels (pages 1–106, mean 19.0). Content is never edited. |
| `gold_test.json` | 50 held-out contracts with original CUAD labels (pages 1–64, mean 15.1; zero filename overlap with dev). Content is never edited. |
| `gold_audit_rules.json` | 24 label-audit rules for dev only: 21 party edits, 2 `expiration_date` additions, 1 `renewal_term` removal across 16 contracts. Applied in memory by `evaluate.py --gold audited`; never written into `gold_dev.json`. |

## Prediction files (`pred_*.jsonl`)

Each line is one model attempt with `filename`, `pipeline`, `version`, `n_pages`, timings, `raw` model JSON, normalised `pred`, `input_mode`, `pages_sent`, and any `error`. Evaluation keeps the **last successful row per filename**.

| File | Pipeline | Prompt / selector | Split | Successful | Notes |
|---|---|---|---|---:|---|
| `pred_A_v1_dev.jsonl` | A | v1 baseline | dev | 50/50 | 65 JSONL rows (includes failed/retried attempts); kept for progression. v1 is not selectable in current code. |
| `pred_A_v2_dev.jsonl` | A | v2 | dev | 49/50 | SPI Energy 2011 returned invalid JSON. Published A_v2. |
| `pred_A_v3_dev.jsonl` | A | v3 | dev | 50/50 | Published A_v3. |
| `pred_B_v2_dev.jsonl` | B | v2 | dev | 48/50 | SPI Energy 2011 and Neon Systems 1999 returned invalid JSON. Published B_v2. |
| `pred_C_v2_dev.jsonl` | C | v2 | dev | 50/50 | Page images; 36×4 pages, 8×2, 5×3, 1×1 at 150 DPI. Published C_v2. |
| `pred_A_v2_test.jsonl` | A | v2 | test | 50/50 | Held-out test, original labels only. |
| `pred_A_v3_test.jsonl` | A | v3 | test | 50/50 | Held-out test, original labels only. |
| `pred_A_v2_dev_retime.jsonl` | A | v2 | dev | 1 row | Re-time of the Fulucai stall (0.8 s read, 33.1 s LLM) with an identical prediction; used only for speed in `compare.py`. |

## Score, error and bootstrap files

For each evaluation tag `<tag>` and gold mode `<gold>`:

- `scores_<tag>_<gold>.csv` — per-field TP, FP, FN, precision, recall and F1 (micro-averaged overall values are the sums of TP/FP/FN across the six rows).
- `errors_<tag>_<gold>.csv` — one row per failed contract-field check with `pred` and `gold`; a `parties` row can contain several mismatched names.
- `bootstrap_<tag>_<gold>.csv` — per-field and `OVERALL` F1 with 95% percentile bootstrap intervals (1,000 contract resamples with replacement, seed 0).

Dev tags exist under both `original` and `audited` gold; test tags exist under `original` only:

| Split | Tag | Original CUAD gold | Audited dev gold (24 rules) |
|---|---|---|---|
| dev | `A_v1_dev` | `scores_A_v1_dev_original.csv`, `errors_A_v1_dev_original.csv`, `bootstrap_A_v1_dev_original.csv` | `scores_A_v1_dev_audited.csv`, `errors_A_v1_dev_audited.csv`, `bootstrap_A_v1_dev_audited.csv` |
| dev | `A_v2_dev` | `scores_A_v2_dev_original.csv`, `errors_A_v2_dev_original.csv`, `bootstrap_A_v2_dev_original.csv` | `scores_A_v2_dev_audited.csv`, `errors_A_v2_dev_audited.csv`, `bootstrap_A_v2_dev_audited.csv` |
| dev | `A_v3_dev` | `scores_A_v3_dev_original.csv`, `errors_A_v3_dev_original.csv`, `bootstrap_A_v3_dev_original.csv` | `scores_A_v3_dev_audited.csv`, `errors_A_v3_dev_audited.csv`, `bootstrap_A_v3_dev_audited.csv` |
| dev | `B_v2_dev` | `scores_B_v2_dev_original.csv`, `errors_B_v2_dev_original.csv`, `bootstrap_B_v2_dev_original.csv` | `scores_B_v2_dev_audited.csv`, `errors_B_v2_dev_audited.csv`, `bootstrap_B_v2_dev_audited.csv` |
| dev | `C_v2_dev` | `scores_C_v2_dev_original.csv`, `errors_C_v2_dev_original.csv`, `bootstrap_C_v2_dev_original.csv` | `scores_C_v2_dev_audited.csv`, `errors_C_v2_dev_audited.csv`, `bootstrap_C_v2_dev_audited.csv` |
| test | `A_v2_test` | `scores_A_v2_test_original.csv`, `errors_A_v2_test_original.csv`, `bootstrap_A_v2_test_original.csv` | — |
| test | `A_v3_test` | `scores_A_v3_test_original.csv`, `errors_A_v3_test_original.csv`, `bootstrap_A_v3_test_original.csv` | — |

Paired bootstrap files (`evaluate.py --paired TAG_A TAG_B ...`, F1(TAG_B) − F1(TAG_A) on shared resamples):

| File | Comparison | Gold | Overall Δ F1 [95% CI] |
|---|---|---|---:|
| `bootstrap_delta_A_v2_dev_vs_A_v3_dev.csv` | A_v3_dev − A_v2_dev | audited | +0.008 [−0.015, +0.034] |
| `bootstrap_delta_A_v2_test_vs_A_v3_test.csv` | A_v3_test − A_v2_test | original (test) | −0.008 [−0.037, +0.021] |

Common-48 check tables (both original and audited gold modes are included; the three-way table also includes all-50 rows for reference):

| File | Contents |
|---|---|
| `scores_common48_A_vs_B_dev_audited.csv` | A_v2 vs B_v2 on the 48-contract common set (14 rows: 2 gold modes × 7 fields including `OVERALL`). |
| `scores_common48_A_vs_B_vs_C_dev_audited.csv` | A_v2 vs B_v2 vs C_v2 on `all50` and `common48` (28 rows: 2 gold modes × 2 sets × 7 fields including `OVERALL`). |

## Speed and comparison outputs

| File | Contents |
|---|---|
| `ocr_timing.csv` | 5 calibration contracts re-OCR'd with Tesseract: 55 pages in 113.2 s → 2.058 s/page pooled, used to estimate B's OCR time in `compare.py`. |
| `comparison.csv` | Wide dev comparison table for A_v2, B_v2, C_v2 under audited and original gold: per-field F1, P/R/F1, median/mean end-to-end seconds, total minutes, overhead/LLM medians, max time and source score file. |
| `comparison.md` | Human-readable version of the comparison with the five key findings. |
| `f1_by_field.png` | Grouped bar chart of audited-gold per-field F1 for A_v2, B_v2, C_v2. |
| `speed_vs_f1.png` | Scatter plot of median end-to-end seconds versus audited-gold overall F1. |

## OCR cache (`ocr/`)

`ocr/` holds 50 JSON files (~2.8 MB): page-by-page Tesseract text for the 50 dev contracts, consumed by Pipeline B. It is derived data, is excluded by `.gitignore`, and is not part of the committed result set. Rebuild it with:

```powershell
python src/ocr.py
```

## Regenerating these files

From the project root with `.venv` active (see the main README for full setup):

```powershell
# Gold files (refuse to overwrite existing files)
python src/build_gold.py
python src/build_gold_test.py

# Predictions (successful contracts are skipped on rerun)
python src/ocr.py
python src/pipeline_a.py --version v2
python src/pipeline_a.py --version v3
python src/pipeline_b.py --version v2
python src/pipeline_c.py --version v2
python src/pipeline_a.py --gold results/gold_test.json --version v2
python src/pipeline_a.py --gold results/gold_test.json --version v3

# Dev scores, original and audited gold (evaluate.py refuses to overwrite)
python src/evaluate.py A_v1_dev original
python src/evaluate.py A_v1_dev audited --gold audited
python src/evaluate.py A_v2_dev original
python src/evaluate.py A_v2_dev audited --gold audited
python src/evaluate.py A_v3_dev original
python src/evaluate.py A_v3_dev audited --gold audited
python src/evaluate.py B_v2_dev original
python src/evaluate.py B_v2_dev audited --gold audited
python src/evaluate.py C_v2_dev original
python src/evaluate.py C_v2_dev audited --gold audited

# Held-out test scores (original labels only)
python src/evaluate.py A_v2_test original --gold-file results/gold_test.json
python src/evaluate.py A_v3_test original --gold-file results/gold_test.json

# Paired comparisons
python src/evaluate.py --paired A_v2_dev A_v3_dev --gold audited
python src/evaluate.py --paired A_v2_test A_v3_test --gold-file results/gold_test.json

# Common-48 tables
python src/common_scores.py --overwrite

# Comparison tables and charts
python src/compare.py --overwrite
```

`common_scores.py` scores the 48 contracts where A_v2, B_v2 and C_v2 all returned a successful prediction, under both original and audited dev gold, and also emits the matching all-50 rows in the three-way table. The original-gold dev bootstrap files (`bootstrap_*_dev_original.csv`) were generated with `bootstrap_f1_intervals` from the same per-contract counts as the saved scores.
