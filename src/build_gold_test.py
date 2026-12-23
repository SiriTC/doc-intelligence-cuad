"""Build the held-out test gold file: 50 CUAD v1 contracts not in the dev set.

Uses the same source, cleaning rules and output shape as src/build_gold.py:
  - dev filenames from results/gold_dev.json are excluded (case-insensitive)
  - the sample uses random_state=7
  - writes results/gold_test.json and never overwrites an existing file
"""

import json
import re
import sys

import pandas as pd
import pdfplumber

from config import GOLD_DEV_PATH, GOLD_TEST_PATH, ROOT

DATA = ROOT / "data" / "CUAD_v1"
DEV_GOLD = GOLD_DEV_PATH
OUT = GOLD_TEST_PATH

N_CONTRACTS = 50
SEED = 7


def clean(value):
    """Convert empty or missing annotation values to None."""
    if pd.isna(value):
        return None
    text = str(value).strip()
    return None if text in ("", "[]", "nan") else text


def normalise_date(value):
    """Convert annotation dates to YYYY-MM-DD; preserve unparseable text."""
    text = clean(value)
    if text is None or "[]" in text:
        return None
    parsed = pd.to_datetime(text, errors="coerce")
    return text if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def normalise_parties(value):
    """Split party names and remove descriptions in parentheses."""
    text = clean(value)
    if text is None:
        return []
    names = [re.sub(r"\(.*?\)", "", part).strip() for part in text.split(";")]
    return [name for name in names if name]


def main():
    if OUT.exists():
        sys.exit(f"Refusing to overwrite {OUT}. Remove it first to rebuild.")

    dev = json.loads(DEV_GOLD.read_text(encoding="utf-8"))
    dev_names = {contract["filename"].strip().lower() for contract in dev}
    print(f"Dev contracts to exclude: {len(dev_names)}")

    df = pd.read_csv(DATA / "master_clauses.csv")
    pdfs = {
        path.name.lower(): path
        for path in (DATA / "full_contract_pdf").rglob("*.pdf")
    }
    df["pdf_path"] = df["Filename"].str.lower().map(pdfs)
    print("Rows with no matching PDF:", df["pdf_path"].isna().sum())
    df = df[df["pdf_path"].notna()]

    before = len(df)
    df = df[~df["Filename"].str.strip().str.lower().isin(dev_names)]
    print(f"Excluded {before - len(df)} dev rows; {len(df)} contracts available")

    sample = df.sample(n=N_CONTRACTS, random_state=SEED)
    gold = []
    for _, row in sample.iterrows():
        with pdfplumber.open(row["pdf_path"]) as pdf:
            n_pages = len(pdf.pages)
        gold.append(
            {
                "filename": row["Filename"],
                "pdf_path": str(row["pdf_path"]),
                "n_pages": n_pages,
                "parties": normalise_parties(row["Parties-Answer"]),
                "agreement_date": normalise_date(row["Agreement Date-Answer"]),
                "effective_date": normalise_date(row["Effective Date-Answer"]),
                "expiration_date": normalise_date(row["Expiration Date-Answer"]),
                "governing_law": clean(row["Governing Law-Answer"]),
                "renewal_term": clean(row["Renewal Term-Answer"]),
            }
        )

    overlap = {
        contract["filename"].strip().lower() for contract in gold
    } & dev_names
    if overlap:
        sys.exit(f"Dev/test overlap: {sorted(overlap)[:3]}")
    if len({contract["filename"] for contract in gold}) != N_CONTRACTS:
        sys.exit("Duplicate filenames in test sample")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(gold, indent=2), encoding="utf-8")

    frame = pd.DataFrame(gold)
    print(f"\nSaved {len(frame)} contracts to {OUT}")
    print("Overlap with dev filenames: 0")
    print(
        "Pages: min",
        frame.n_pages.min(),
        "max",
        frame.n_pages.max(),
        "avg",
        round(frame.n_pages.mean(), 1),
    )
    print("\nContracts with a value for each field:")
    for column in [
        "agreement_date",
        "effective_date",
        "expiration_date",
        "governing_law",
        "renewal_term",
    ]:
        print(f"  {column:16s} {frame[column].notna().sum()}/{len(frame)}")
    print(f"  {'parties':16s} {(frame.parties.str.len() > 0).sum()}/{len(frame)}")


if __name__ == "__main__":
    main()
