"""Build the development gold file: 50 CUAD v1 contracts (random_state=42).

Writes results/gold_dev.json. The output file is never overwritten.
"""

import json
import re
import sys

import pandas as pd
import pdfplumber

from config import GOLD_DEV_PATH, ROOT

DATA = ROOT / "data" / "CUAD_v1"
OUT = GOLD_DEV_PATH

N_CONTRACTS = 50
SEED = 42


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

    df = pd.read_csv(DATA / "master_clauses.csv")
    pdfs = {
        path.name.lower(): path
        for path in (DATA / "full_contract_pdf").rglob("*.pdf")
    }
    df["pdf_path"] = df["Filename"].str.lower().map(pdfs)
    print("Rows with no matching PDF:", df["pdf_path"].isna().sum())
    df = df[df["pdf_path"].notna()]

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

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(gold, indent=2), encoding="utf-8")

    frame = pd.DataFrame(gold)
    print(f"\nSaved {len(frame)} contracts to {OUT}")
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

    print("\nDates that did not parse (kept as text):")
    for column in ["agreement_date", "effective_date", "expiration_date"]:
        bad = [
            value
            for value in frame[column].dropna()
            if not re.match(r"\d{4}-\d{2}-\d{2}$", value)
        ]
        print(f"  {column}: {bad[:5]}")


if __name__ == "__main__":
    main()
