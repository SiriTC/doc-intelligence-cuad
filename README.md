# Contract Field Extraction with LLMs

## Description

This project pulls six key fields out of commercial contract PDFs and returns them as structured JSON. It compares three ways of giving the contract to a language model: the PDF's own text, OCR text, and page images. Each version is scored against labelled data from the CUAD dataset.

## Tech stack

| Area | Tools |
|---|---|
| **Model** | `qwen3.5:4b` (open-source, 4B parameters, vision + text), run locally with **Ollama** |
| **Language** | Python 3.11 |
| **Structured output** | Pydantic (JSON schema the model must follow) |
| **PDF and OCR** | pdfplumber (text layer), PyMuPDF (page rendering), Tesseract + pytesseract (OCR) |
| **Data and evaluation** | pandas, python-dateutil, difflib (fuzzy matching), bootstrap confidence intervals |
| **Charts and demo** | matplotlib, Streamlit |
| **Testing** | pytest |

## Variables (extracted fields)

| Field | Meaning | Example |
|---|---|---|
| `parties` | Legal names of the contracting parties | `["Acme Corp", "Beta LLC"]` |
| `agreement_date` | Date the contract was signed | `2019-05-01` |
| `effective_date` | Date the contract takes effect | `2019-06-01` |
| `expiration_date` | End date, or `perpetual`, or `null` | `2021-06-01` |
| `governing_law` | State or country whose law applies | `Delaware` |
| `renewal_term` | Automatic renewal period, if any | `1 year` |

Two helper fields, `initial_term` and `term_start`, let the code calculate an end date when the contract only gives a duration ("for two years from the Effective Date").

## Modes of input

| Pipeline | What the model receives | Tools |
|---|---|---|
| **A: PDF text** | Text layer of the PDF | pdfplumber |
| **B: OCR text** | Text read from page images | PyMuPDF + Tesseract |
| **C: Page images** | Up to 4 page images (vision model) | PyMuPDF |

For long contracts, A and B fall back to the most relevant pages, chosen by keyword (term, governing law, renewal and so on).

## Architecture / workflow

```mermaid
flowchart LR
    PDF[Contract PDF] --> A[A: PDF text]
    PDF --> B[B: OCR text]
    PDF --> C[C: Page images]
    A --> LLM[LLM with JSON schema]
    B --> LLM
    C --> LLM
    LLM --> N[Normalise and calculate dates]
    N --> J[JSON output]
    J --> E[Evaluate: precision, recall, F1]
    J --> D[Streamlit demo]
```

1. **Prepare input:** text, OCR text, or images, depending on the pipeline.
2. **Extract:** the model fills a fixed JSON schema (Pydantic).
3. **Post-process:** clean up dates, names and law text. Python calculates the end date from term + start date.
4. **Evaluate:** compare with the gold labels and report precision, recall, F1 and 95% bootstrap intervals.

## Data

- **Source:** [CUAD v1](https://github.com/TheAtticusProject/cuad), 510 commercial contracts with expert labels.
- **Dev set:** 50 contracts (`random_state=42`), used for building and tuning.
- **Test set:** 50 different contracts (`random_state=7`), held out and used only for the final check.
- The dataset is not included in this repo. Download it into `data/`.

## Rules

**Matching rules (how a prediction counts as correct)**
- Dates are compared in `YYYY-MM-DD` format.
- Party names and governing law use fuzzy matching (similarity ≥ 0.85) after removing suffixes like "Inc." and "LLC".
- Renewal terms are reduced to a standard form ("one (1) year" → "1 year").
- Micro F1 is computed over all fields and contracts. A missing prediction counts as an error.

**Project rules**
- The LLM extracts and Python calculates. The model never does date arithmetic.
- Label fixes come only from the contract text, never from model output. Fixes are applied to dev only, and original-label scores are always reported too.
- The test set was never used for tuning.

## Results

**Dev set (50 contracts)**

| Pipeline | F1 (original labels) | F1 (audited labels) | Median time / contract |
|---|---:|---:|---:|
| A: PDF text | **0.852** | **0.893** | **48 s** |
| B: OCR text | 0.837 | 0.882 | 71 s |
| C: Page images | 0.762 | 0.798 | 111 s |

**Held-out test set (50 new contracts, original labels)**

| Version | F1 [95% CI] |
|---|---:|
| A_v2 | **0.795** [0.745, 0.846] |
| A_v3 | 0.788 [0.738, 0.836] |

**Key findings**
- PDF text (A) is the most accurate and the fastest. OCR (B) ties with A on the contracts both completed, so OCR quality is not the bottleneck.
- Page images (C) are slower and weaker because the model sees only 4 pages.
- `expiration_date` is the hardest field.
- A_v3 looked better on dev, but a paired bootstrap shows no real difference on either set (test Δ −0.008, CI −0.037 to +0.021).

## How to run

```bash
pip install -r requirements.txt
ollama pull qwen3.5:4b
python src/pipeline_a.py --version v2      # run extraction
python src/evaluate.py A_v2_dev original   # score it
streamlit run app.py                       # demo
```
