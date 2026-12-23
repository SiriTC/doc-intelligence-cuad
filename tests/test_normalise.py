import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from evaluate import canonical_term
from normalise import (
    normalise_governing_law,
    normalise_party_name,
    normalise_party_names,
    normalise_prediction,
)
from schema import ContractFields


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Delaware, U.S.A", "Delaware"),
        ("New York, United States of America", "New York"),
        ("Illinois and the United States of America", "Illinois"),
        ("Province of Ontario", "Ontario"),
        ("Ontario, Canada", "Ontario"),
        ("Substantive laws of the Netherlands", "Netherlands"),
        ("PRC Laws", "People's Republic of China"),
        ("the laws of the State of Delaware", "Delaware"),
        ("Cyprus", "Cyprus"),
        ("the internal laws of the State of New York", "New York"),
        ("THE INTERNAL LAWS OF THE STATE OF NEW YORK", "NEW YORK"),
        ("The Internal Laws of the State of Delaware", "Delaware"),
        ("New York and of the United States of America", "New York"),
        ("New York, and the United States of America", "New York"),
        (
            "the internal laws of the State of New York and of the United States of America",
            "New York",
        ),
    ],
)
def test_normalise_governing_law(raw, expected):
    assert normalise_governing_law(raw) == expected


@pytest.mark.parametrize(
    "raw",
    ["one-year", "one year", "one (1) year each", "1 year", "successive 1 year"],
)
def test_canonical_term_one_year(raw):
    assert canonical_term(raw) == "1 year"


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Sagebrush, a California general partnership", "Sagebrush"),
        ("Biopure Corporation, a Delaware corporation", "Biopure Corporation"),
        ("Widget LLC, a limited liability company", "Widget LLC"),
        ("PlanetCAD Inc., a corporation", "PlanetCAD Inc."),
        ("Acme, Inc.", "Acme, Inc."),
    ],
)
def test_normalise_party_name_strips_descriptors(raw, expected):
    assert normalise_party_name(raw) == expected


def test_normalise_party_names_strips_blank_and_descriptor():
    assert normalise_party_names(
        [
            "Sagebrush, a California general partnership",
            " ",
            None,
            "ToyoWest Management Inc.",
        ]
    ) == ["Sagebrush", "ToyoWest Management Inc."]


def test_schema_has_term_fields():
    assert {"initial_term", "term_start"} <= set(ContractFields.model_fields)


def test_expiration_calculated_years_from_effective_date():
    prediction = normalise_prediction(
        {
            "effective_date": "2010-10-22",
            "initial_term": "two (2) years",
            "term_start": "effective_date",
        }
    )
    assert prediction["expiration_date"] == "2012-10-22"
    assert prediction["expiration_source"] == "calculated"


def test_expiration_calculated_months_from_effective_date():
    prediction = normalise_prediction(
        {
            "effective_date": "2000-03-31",
            "initial_term": "sixty (60) months",
            "term_start": "effective_date",
        }
    )
    assert prediction["expiration_date"] == "2005-03-31"
    assert prediction["expiration_source"] == "calculated"


def test_expiration_calculated_from_agreement_date():
    prediction = normalise_prediction(
        {
            "agreement_date": "1994-04-15",
            "initial_term": "1 year",
            "term_start": "agreement_date",
        }
    )
    assert prediction["expiration_date"] == "1995-04-15"
    assert prediction["expiration_source"] == "calculated"


def test_expiration_stated_is_not_overwritten():
    prediction = normalise_prediction(
        {
            "effective_date": "2010-10-22",
            "expiration_date": "2012-01-01",
            "initial_term": "2 years",
            "term_start": "effective_date",
        }
    )
    assert prediction["expiration_date"] == "2012-01-01"
    assert prediction["expiration_source"] == "stated"


def test_expiration_perpetual_is_stated():
    prediction = normalise_prediction({"expiration_date": "perpetual"})
    assert prediction["expiration_date"] == "perpetual"
    assert prediction["expiration_source"] == "stated"


def test_expiration_not_calculated_without_start_date_or_valid_term():
    prediction = normalise_prediction(
        {"initial_term": "2 years", "term_start": "effective_date"}
    )
    assert prediction["expiration_date"] is None
    assert prediction["expiration_source"] is None

    prediction = normalise_prediction(
        {
            "effective_date": "2010-10-22",
            "initial_term": "soon",
            "term_start": "effective_date",
        }
    )
    assert prediction["expiration_date"] is None
    assert prediction["expiration_source"] is None


def test_expiration_accepts_term_start_returned_as_actual_date():
    prediction = normalise_prediction(
        {
            "effective_date": "2012-03-01",
            "agreement_date": "2012-03-14",
            "initial_term": "one (1) year",
            "term_start": "2012-03-01",
        }
    )
    assert prediction["expiration_date"] == "2013-03-01"
    assert prediction["expiration_source"] == "calculated"
    assert prediction["term_start"] == "effective_date"


def test_expiration_ignores_unknown_term_start_date():
    prediction = normalise_prediction(
        {
            "effective_date": "2012-03-01",
            "initial_term": "1 year",
            "term_start": "2001-01-01",
        }
    )
    assert prediction["expiration_date"] is None
    assert prediction["expiration_source"] is None


def test_leap_day_anniversary():
    prediction = normalise_prediction(
        {
            "effective_date": "2020-02-29",
            "initial_term": "1 year",
            "term_start": "effective_date",
        }
    )
    assert prediction["expiration_date"] == "2021-02-28"
