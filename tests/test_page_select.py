import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from page_select import (
    V3_KEYWORD_PATTERNS,
    matched_keyword_types,
    select_pages_v2,
    select_pages_v3,
)


def test_v3_has_required_keyword_types():
    assert {
        "term_of_this",
        "term_and_termination",
        "remain_in_effect",
        "continue_in_effect",
    } <= set(V3_KEYWORD_PATTERNS)


def test_v3_term_of_this_generalises_to_named_agreement_or_contract():
    for phrase in [
        "The term of this Agreement begins on the Effective Date.",
        "The term of this Supply Agreement shall begin on the Effective Date.",
        "The term of this Master Services Agreement is two years.",
        "The term of this Contract is one year.",
        "The term of the Agreement is set out below.",
    ]:
        assert "term_of_this" in matched_keyword_types(phrase), phrase


def test_v3_term_of_this_does_not_match_unrelated_terms():
    assert "term_of_this" not in matched_keyword_types(
        "The terms of this Agreement are defined below."
    )
    assert "term_of_this" not in matched_keyword_types(
        "The term of this Lease is five years."
    )


def test_v3_new_term_clause_keywords():
    assert "term_and_termination" in matched_keyword_types(
        "7. Term and Termination."
    )
    assert "remain_in_effect" in matched_keyword_types(
        "This Agreement shall remain in effect until terminated."
    )
    assert "remain_in_effect" in matched_keyword_types(
        "The obligation remains in effect for two years."
    )
    assert "continue_in_effect" in matched_keyword_types(
        "The license shall continue in effect until terminated."
    )
    assert "continue_in_effect" in matched_keyword_types(
        "The rights continues in effect."
    )


def test_v3_counts_distinct_keyword_types_not_raw_hits():
    repeated = "expiration " * 50
    diverse = "This Agreement shall be governed by the laws of the State of Delaware."
    assert matched_keyword_types(repeated) == {"expiration"}
    assert len(matched_keyword_types(diverse)) >= 2


def test_select_pages_v3_ranks_distinct_types_above_repeated_single_keyword():
    pages = [
        "title page",
        "parties page",
        "expiration " * 40,
        "Governing law: governed by the laws of the state. Effective date: 2020-01-01.",
    ]
    assert select_pages_v3(pages, max_extra=1) == [0, 1, 3]


def test_select_pages_v2_still_ranks_raw_hits():
    pages = [
        "title page",
        "parties page",
        "expiration " * 40,
        "governed by the laws of the state. effective date: 2020-01-01.",
    ]
    assert select_pages_v2(pages, max_extra=1) == [0, 1, 2]


def test_select_pages_keeps_first_pages_and_respects_max_extra():
    pages = ["front"] * 10
    pages[5] = "This Agreement shall remain in effect until terminated."
    pages[7] = "Governing law and expiration and effective date."
    assert select_pages_v3(pages, first_n=2, max_extra=1) == [0, 1, 7]
    assert select_pages_v3(pages, first_n=2, max_extra=0) == [0, 1]
    assert select_pages_v3(["only one page"], first_n=2, max_extra=4) == [0]


def test_select_pages_sorted_without_duplicates():
    pages = ["governed by expiration effective date renew commence"] * 6
    chosen = select_pages_v3(pages, first_n=2, max_extra=4)
    assert chosen == sorted(set(chosen))
    assert len(chosen) <= 6
