"""Normalise raw model output into the scoring format."""

import re

import pandas as pd
from dateutil.relativedelta import relativedelta

TERM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}

COUNTRY_SUFFIX = re.compile(
    r"(?:,\s*(?:and\s+)?(?:(?:of|the)\s+)*|\s+and\s+(?:(?:of|the)\s+)*)"
    r"(?:united\s+states(?:\s+of\s+america)?|u\.?\s*s\.?\s*a\.?|canada|united\s+kingdom)\.?$",
    re.IGNORECASE,
)

PARTY_DESCRIPTOR = re.compile(
    r",\s*(?:a|an)\s+[a-z .'&-]*?\b(?:general partnership|limited partnership|"
    r"limited liability company|limited company|corporation|company|"
    r"partnership|incorporated|association|trust|foundation)\s*\.?$",
    re.IGNORECASE,
)


def normalise_date(value):
    """Return YYYY-MM-DD, 'perpetual', or None for blank/unparseable dates."""
    if not value:
        return None
    text = str(value).strip()
    if text.lower() in ("null", "none", "n/a", ""):
        return None
    if "perpetual" in text.lower():
        return "perpetual"
    parsed = pd.to_datetime(text, errors="coerce")
    return text if pd.isna(parsed) else parsed.strftime("%Y-%m-%d")


def parse_term_delta(value):
    """Convert '2 years' / 'two (2) years' / 'sixty (60) months' to a relativedelta."""
    if not value:
        return None
    text = str(value).lower()
    for word, number in TERM_WORDS.items():
        text = re.sub(rf"\b{word}\b", str(number), text)
    match = re.search(r"(?<![\d.])(\d+)\s*\)?\s*[-–]?\s*(years?|months?|days?)\b", text)
    if not match:
        return None
    number, unit = int(match.group(1)), match.group(2)
    if unit.startswith("year"):
        return relativedelta(years=number)
    if unit.startswith("month"):
        return relativedelta(months=number)
    return relativedelta(days=number)


def add_term(start_date, term):
    """Add a stated term to a start date (YYYY-MM-DD); None if either is unusable."""
    delta = parse_term_delta(term)
    if not start_date or delta is None:
        return None
    parsed = pd.to_datetime(start_date, errors="coerce")
    if pd.isna(parsed):
        return None
    return (parsed.date() + delta).strftime("%Y-%m-%d")


def normalise_governing_law(value):
    """Reduce a governing-law phrase to a clean jurisdiction name."""
    if not value:
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    text = text.rstrip(" .")
    # Remove leading boilerplate such as "the internal laws of the State of".
    text = re.sub(
        r"^(?:the\s+)?(?:(?:substantive|internal|procedural)\s+)?"
        r"(?:(?:laws?\s+of\s+)?(?:the\s+)?(?:state|commonwealth|province)\s+of\s+"
        r"|laws?\s+of\s+(?:the\s+)?)",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Remove a country suffix only after a comma or "and" so names like
    # "Cyprus" are left intact.
    text = COUNTRY_SUFFIX.sub("", text)
    text = re.sub(
        r"^prc(?:\s+laws?)?$", "People's Republic of China", text, flags=re.IGNORECASE
    )
    return text.strip(" .,") or None


def normalise_party_name(value):
    """Strip a trailing entity description such as ', a California partnership'."""
    if value is None:
        return None
    text = " ".join(str(value).split()).strip()
    text = PARTY_DESCRIPTOR.sub("", text)
    return text.strip(" ,")


def normalise_party_names(values):
    """Clean party names and drop blanks."""
    names = []
    for value in values or []:
        name = normalise_party_name(value)
        if name:
            names.append(name)
    return names


def normalise_prediction(prediction):
    """Apply all normalisation rules to one raw model prediction."""
    agreement_date = normalise_date(prediction.get("agreement_date"))
    effective_date = normalise_date(prediction.get("effective_date"))
    expiration_date = normalise_date(prediction.get("expiration_date"))
    expiration_source = "stated" if expiration_date else None

    initial_term = (
        str(prediction.get("initial_term")).strip()
        if prediction.get("initial_term")
        else None
    )
    raw_start = str(prediction.get("term_start") or "").strip()
    start_key = re.sub(r"[\s-]+", "_", raw_start.lower()) or None
    dates = {"effective_date": effective_date, "agreement_date": agreement_date}
    start = dates.get(start_key)

    if start is None and start_key:
        # Tolerate a model returning the start date itself instead of the field name.
        candidate = normalise_date(raw_start)
        for name, value in dates.items():
            if candidate and value and candidate == value:
                start, start_key = value, name
                break

    if expiration_date is None and initial_term and start:
        calculated = add_term(start, initial_term)
        if calculated:
            expiration_date, expiration_source = calculated, "calculated"

    return {
        "parties": normalise_party_names(prediction.get("parties")),
        "agreement_date": agreement_date,
        "effective_date": effective_date,
        "expiration_date": expiration_date,
        "expiration_source": expiration_source,
        "initial_term": initial_term,
        "term_start": start_key,
        "governing_law": normalise_governing_law(prediction.get("governing_law")),
        "renewal_term": (prediction.get("renewal_term") or None),
    }
