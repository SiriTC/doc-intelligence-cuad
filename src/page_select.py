"""Keyword-based page selection for long contracts."""

import re

# Version 2 selector: count raw keyword matches.
V2_KEYWORDS = re.compile(
    r"governed by|governing law|laws of the state|term of this agreement|"
    r"shall expire|expiration|renew|effective date|commence",
    re.I,
)

# Version 3 selector: score each page once per distinct keyword type.
V3_KEYWORD_PATTERNS = {
    "governed_by": re.compile(r"governed by", re.I),
    "governing_law": re.compile(r"governing law", re.I),
    "laws_of_state": re.compile(r"laws of the state", re.I),
    # Matches phrases such as "term of this Agreement", "term of this Supply Agreement".
    "term_of_this": re.compile(
        r"\bterm of (?:this|the)(?:\s+[a-z0-9][a-z0-9'-]*){0,5}\s+(?:agreement|contract)\b",
        re.I,
    ),
    "term_and_termination": re.compile(r"\bterm and termination\b", re.I),
    "remain_in_effect": re.compile(r"\bremain(?:s)? in effect\b", re.I),
    "continue_in_effect": re.compile(r"\bcontinue(?:s)? in effect\b", re.I),
    "shall_expire": re.compile(r"shall expire", re.I),
    "expiration": re.compile(r"expiration", re.I),
    "renew": re.compile(r"renew", re.I),
    "effective_date": re.compile(r"effective date", re.I),
    "commence": re.compile(r"commence", re.I),
}


def select_pages_v2(pages, first_n=2, max_extra=4):
    """Keep the first pages plus pages with the most raw keyword matches."""
    keep = set(range(min(first_n, len(pages))))
    scored = [
        (len(V2_KEYWORDS.findall(text)), index)
        for index, text in enumerate(pages)
        if index not in keep
    ]
    best = sorted([item for item in scored if item[0] > 0], reverse=True)[:max_extra]
    keep.update(index for _, index in best)
    return sorted(keep)


def matched_keyword_types(text):
    """Return the set of v3 keyword-type names found on one page."""
    return {
        name for name, pattern in V3_KEYWORD_PATTERNS.items() if pattern.search(text)
    }


def select_pages_v3(pages, first_n=2, max_extra=4):
    """Keep the first pages plus pages with the most distinct keyword types."""
    keep = set(range(min(first_n, len(pages))))
    scored = [
        (len(matched_keyword_types(text)), index)
        for index, text in enumerate(pages)
        if index not in keep
    ]
    best = sorted([item for item in scored if item[0] > 0], reverse=True)[:max_extra]
    keep.update(index for _, index in best)
    return sorted(keep)


def join_pages(pages, indices):
    """Join selected pages with a visible page marker for the prompt."""
    return "\n\n".join(f"[Page {index + 1}]\n{pages[index]}" for index in indices)
