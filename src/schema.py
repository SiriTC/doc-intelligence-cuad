"""Contract field schema and versioned extraction prompts."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class ContractFields(BaseModel):
    parties: list[str] = Field(
        description="Legal names of the contracting parties, without roles"
    )
    agreement_date: Optional[str] = Field(
        description="Date signed, YYYY-MM-DD, or null"
    )
    effective_date: Optional[str] = Field(
        description="Date it takes effect, YYYY-MM-DD, or null if not a fixed date"
    )
    expiration_date: Optional[str] = Field(
        description=(
            "End date YYYY-MM-DD ONLY if explicitly stated in the contract, 'perpetual' "
            "if it has no fixed end and continues until terminated, or null"
        )
    )
    initial_term: Optional[str] = Field(
        description="Stated initial term length only, e.g. '2 years' or '36 months', or null"
    )
    term_start: Optional[Literal["effective_date", "agreement_date"]] = Field(
        description=(
            "Which date the initial term counts from: 'effective_date', "
            "'agreement_date', or null"
        )
    )
    governing_law: Optional[str] = Field(
        description="State or country whose law governs, e.g. 'Nevada', or null"
    )
    renewal_term: Optional[str] = Field(
        description="Automatic renewal term, e.g. 'successive 1 year', or null"
    )


# Version 2 prompt (frozen): reproduces the A_v2 baseline and the B_v2/C_v2 runs.
SYSTEM_PROMPT_V2 = (
    "You extract fields from contracts. Use only what the contract says. "
    "If a field is missing, return null. Never guess. Write all dates as YYYY-MM-DD. "
    "Copy dates exactly as written, or leave them null; never calculate or infer a date. "
    "If the contract gives an end date, copy it into expiration_date. If it states a term length "
    "instead (such as '2 years' or '36 months'), copy that wording into initial_term and set "
    "term_start to 'effective_date' or 'agreement_date' for the date it counts from. "
    "Use expiration_date = 'perpetual' when the agreement has no fixed end date and continues "
    "until one of the parties terminates it. Do not put 'perpetual' in initial_term."
)

# Version 3 prompt: limits 'perpetual' to a term/termination clause that says the
# agreement continues until terminated or is terminable on notice.
SYSTEM_PROMPT_V3 = (
    "You extract fields from contracts. Use only what the contract says. "
    "If a field is missing, return null. Never guess. Write all dates as YYYY-MM-DD. "
    "Copy dates exactly as written, or leave them null; never calculate or infer a date. "
    "If the contract gives an end date, copy it into expiration_date. If it states a term length "
    "instead (such as '2 years' or '36 months'), copy that wording into initial_term and set "
    "term_start to 'effective_date' or 'agreement_date' for the date it counts from. "
    "Use expiration_date = 'perpetual' when the agreement's own term or termination clause says "
    "it has no fixed end: it continues until terminated, or either party may terminate it on "
    "notice. Leave expiration_date null if the contract has no agreement term or termination "
    "clause at all. A 'perpetual' licence or other right granted in the contract is not the "
    "agreement's own term. Do not put 'perpetual' in initial_term. Important: if a term or "
    "termination clause says the agreement continues until terminated or is terminable on "
    "notice, set expiration_date to 'perpetual', even when no end date is given and the word "
    "'perpetual' never appears."
)

PROMPTS = {"v2": SYSTEM_PROMPT_V2, "v3": SYSTEM_PROMPT_V3}
SYSTEM_PROMPT = SYSTEM_PROMPT_V3
