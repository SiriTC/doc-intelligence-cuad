"""Flag potentially noisy party labels in the development gold file.

Read-only helper: results/gold_dev.json is never modified.
"""

import json
import re

from config import GOLD_DEV_PATH

ROLE_TERMS = {
    "company", "consultant", "agent", "sales agent", "purchaser", "merchant",
    "franchisee", "franchisor", "member", "borrower", "lender", "licensor",
    "licensee", "buyer", "seller", "supplier", "distributor", "contractor",
    "employer", "employee", "guarantor", "trustee", "party",
}
ROLE_JOIN = re.compile(r"\s*(?:,|/|\band\b|\bor\b|&)\s*", re.I)
LEGAL_SUFFIX = re.compile(
    r"\b(?:inc|llc|ltd|limited|lp|llp|corp|corporation|co|company|plc|"
    r"s\.?a\.?|gmbh|nv|ag|trust|partnership)\.?,?\s*$",
    re.I,
)
SUFFIX_WORDS = {
    "inc", "llc", "ltd", "limited", "lp", "llp", "corp", "corporation",
    "co", "company", "plc", "sa", "gmbh", "nv", "ag",
}
QUOTES = re.compile(r'["“”]')
BRACKET_ONLY = re.compile(r"^[\[\]\(\)\s]+$")
GENERIC_TERM = re.compile(
    r"\bthe\s+(?:company|purchaser|merchant|agent|consultant|parties|party)\b", re.I
)
DESCRIPTOR = re.compile(
    r"\b(?:individually as|collectively as|and/or|affiliates?|operating with|"
    r"operating under|service name|formerly known as|its associated|chapter 11|debtors?)\b",
    re.I,
)
KNOWN_TYPOS = {"kowledge": "knowledge", "inpossession": "in possession"}


def is_role_only(raw: str) -> bool:
    """Return True when a label lists only role words rather than names."""
    chunks = [chunk.strip(" .") for chunk in ROLE_JOIN.split(raw) if chunk.strip(" .")]
    if not chunks:
        return False
    for chunk in chunks:
        chunk = re.sub(r"^(?:the|a|an)\s+", "", chunk, flags=re.I).strip().lower()
        if chunk not in ROLE_TERMS and not re.fullmatch(r"party\s+[a-z0-9]+", chunk):
            return False
    return True


def _tokens(raw: str) -> set:
    """Return lowercase name tokens without common legal suffixes."""
    words = re.sub(r"[^a-z0-9 ]", " ", raw.lower()).split()
    return {word for word in words if word not in SUFFIX_WORDS}


def _alias_flags(entries):
    """Flag likely alias or duplicate pairs such as 'Kathy Ireland' and 'Kathy Ireland, Inc.'."""
    reasons = {index: [] for index in range(len(entries))}
    for first in range(len(entries)):
        for second in range(first + 1, len(entries)):
            entry_a, entry_b = entries[first], entries[second]
            if (
                " and " in entry_a.lower()
                or " and " in entry_b.lower()
                or BRACKET_ONLY.fullmatch(entry_a)
                or BRACKET_ONLY.fullmatch(entry_b)
            ):
                continue
            tokens_a, tokens_b = _tokens(entry_a), _tokens(entry_b)
            if not tokens_a or not tokens_b or not (
                tokens_a <= tokens_b or tokens_b <= tokens_a
            ):
                continue
            suffix_a = bool(LEGAL_SUFFIX.search(entry_a.strip()))
            suffix_b = bool(LEGAL_SUFFIX.search(entry_b.strip()))
            if suffix_a != suffix_b:
                target = first if not suffix_a else second
                other = entry_b if target == first else entry_a
                reasons[target].append(f"possible alias of '{other}'")
            elif not suffix_a and not suffix_b:
                reasons[first].append(f"overlaps with '{entry_b}'")
                reasons[second].append(f"overlaps with '{entry_a}'")
    return reasons


def reasons_for(raw: str) -> list:
    """Return the audit reasons for one party label."""
    text = str(raw).strip()
    reasons = []
    if not text or BRACKET_ONLY.fullmatch(text):
        reasons.append("empty/bracket-only")
    else:
        if is_role_only(text):
            reasons.append("role/placeholder only")
        if QUOTES.search(text):
            reasons.append("contains quoted nickname")
        if DESCRIPTOR.search(text) or GENERIC_TERM.search(text):
            reasons.append("descriptive/defined-term phrase")
        for typo, fix in KNOWN_TYPOS.items():
            if typo in text.lower():
                reasons.append(f"known typo '{typo}' (should be '{fix}')")
        if re.search(r"\s{2,}|\xa0", text):
            reasons.append("odd whitespace")
        if len(text) <= 8:
            reasons.append(f"very short ({len(text)} chars)")
        has_and = (" and " in text.lower()) or ("and/or" in text.lower())
        if has_and and not is_role_only(text):
            join_evidence = (
                GENERIC_TERM.search(text)
                or DESCRIPTOR.search(text)
                or QUOTES.search(text)
            )
            if join_evidence or not LEGAL_SUFFIX.search(text):
                reasons.append("joins terms with 'and'")
    return reasons


def audit(gold):
    """Return one dictionary per flagged party entry."""
    flagged = []
    for contract in gold:
        parties = contract.get("parties") or []
        alias = _alias_flags(parties)
        for index, entry in enumerate(parties):
            reasons = reasons_for(entry) + alias[index]
            if reasons:
                flagged.append(
                    {
                        "filename": contract["filename"],
                        "entry": entry,
                        "reasons": reasons,
                    }
                )
    return flagged


def main():
    gold = json.loads(GOLD_DEV_PATH.read_text(encoding="utf-8"))
    flagged = audit(gold)
    for row in flagged:
        print(f"{row['filename']} | {row['entry']!r} | {'; '.join(row['reasons'])}")
    contracts = len({row["filename"] for row in flagged})
    print(f"\n{len(flagged)} flagged entries across {contracts} contracts")


if __name__ == "__main__":
    main()
