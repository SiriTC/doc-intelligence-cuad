"""Schema-constrained local LLM calls for contract text and page images."""

import time

import ollama

from config import MODEL, NUM_CTX
from normalise import normalise_prediction
from schema import ContractFields, SYSTEM_PROMPT

JSON_RETRIES = 1

RETRY_PROMPT = (
    "Your previous reply was not valid JSON for the schema (it may be cut off or malformed). "
    "Return the complete JSON object again, with every field filled in and no extra text."
)


def _request_json(messages: list[dict], json_retries: int):
    """Ask Ollama for schema-constrained JSON, retrying only malformed JSON replies.

    Returns (raw_dict, response, retries_used, error). Ollama/request errors are
    returned immediately so the pipeline fallback ladder can handle them.
    """
    chat_messages = list(messages)
    for attempt in range(json_retries + 1):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=chat_messages,
                format=ContractFields.model_json_schema(),
                options={"temperature": 0, "num_ctx": NUM_CTX},
                think=False,
            )
        except Exception as error:  # e.g. context length or server unavailable
            return None, None, attempt, repr(error)

        try:
            raw = ContractFields.model_validate_json(response.message.content).model_dump()
            return raw, response, attempt, None
        except Exception as error:
            if attempt >= json_retries:
                return None, response, attempt, repr(error)
            chat_messages = list(messages) + [
                {"role": "assistant", "content": response.message.content or ""},
                {"role": "user", "content": RETRY_PROMPT},
            ]
    return None, None, json_retries, "JSON retry loop ended unexpectedly"


def extract_from_text(
    text: str,
    prompt: str = SYSTEM_PROMPT,
    json_retries: int = JSON_RETRIES,
) -> dict:
    """Extract contract fields from text and return prediction, timing and token counts."""
    start = time.time()
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": f"Extract the fields from this contract:\n\n{text}"},
    ]
    raw, response, retries_used, error = _request_json(messages, json_retries)
    if error:
        return {
            "raw": None,
            "pred": None,
            "llm_secs": round(time.time() - start, 1),
            "truncated": None,
            "json_retries_used": retries_used,
            "error": error,
        }
    return {
        "raw": raw,
        "pred": normalise_prediction(raw),
        "tokens_in": response.prompt_eval_count,
        "tokens_out": response.eval_count,
        "llm_secs": round(time.time() - start, 1),
        "approx_input_tokens": len(text) // 4,
        "truncated": len(text) // 4 > NUM_CTX,
        "json_retries_used": retries_used,
        "error": None,
    }


def extract_from_images(
    images: list[bytes],
    context: str = "",
    prompt: str = SYSTEM_PROMPT,
    json_retries: int = JSON_RETRIES,
) -> dict:
    """Extract contract fields from page images using the same schema and normalisation."""
    start = time.time()
    user_prompt = "Extract the fields from these contract page images."
    if context:
        user_prompt += f" {context}"
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_prompt, "images": images},
    ]
    raw, response, retries_used, error = _request_json(messages, json_retries)
    if error:
        return {
            "raw": None,
            "pred": None,
            "tokens_in": None,
            "tokens_out": None,
            "llm_secs": round(time.time() - start, 1),
            "approx_input_tokens": None,
            "truncated": None,
            "json_retries_used": retries_used,
            "error": error,
        }
    return {
        "raw": raw,
        "pred": normalise_prediction(raw),
        "tokens_in": response.prompt_eval_count,
        "tokens_out": response.eval_count,
        "llm_secs": round(time.time() - start, 1),
        "approx_input_tokens": None,
        "truncated": None,
        "json_retries_used": retries_used,
        "error": None,
    }
