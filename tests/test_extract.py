import json
import sys
from pathlib import Path
from types import SimpleNamespace

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import extract
from schema import PROMPTS, SYSTEM_PROMPT_V2, SYSTEM_PROMPT_V3

VALID = {
    "parties": ["Acme Inc.", "Beta LLC"],
    "agreement_date": "2020-01-01",
    "effective_date": "2020-01-01",
    "expiration_date": None,
    "initial_term": "2 years",
    "term_start": "effective_date",
    "governing_law": "Delaware",
    "renewal_term": None,
}


def _resp(content):
    return SimpleNamespace(
        message=SimpleNamespace(content=content),
        prompt_eval_count=100,
        eval_count=20,
    )


def test_prompts_versioned_and_v3_has_perpetual_rules():
    assert PROMPTS["v2"] == SYSTEM_PROMPT_V2
    assert PROMPTS["v3"] == SYSTEM_PROMPT_V3
    assert SYSTEM_PROMPT_V2 != SYSTEM_PROMPT_V3
    low = SYSTEM_PROMPT_V3.lower()
    assert "continues until terminated" in low
    assert "terminate it on notice" in low
    assert "no agreement term or termination clause" in low
    assert "even when no end date is given" in low
    assert "licence" in low


def test_text_retries_once_on_invalid_json(monkeypatch):
    calls = []
    replies = iter(['{"parties": ["Acme', json.dumps(VALID)])

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return _resp(next(replies))

    monkeypatch.setattr(extract.ollama, "chat", fake_chat)
    result = extract.extract_from_text("contract text", prompt="P", json_retries=1)
    assert result["error"] is None
    assert result["raw"]["parties"] == ["Acme Inc.", "Beta LLC"]
    assert result["json_retries_used"] == 1
    assert len(calls) == 2
    assert calls[0]["messages"][0]["content"] == "P"
    assert calls[1]["messages"][-2]["role"] == "assistant"
    assert calls[1]["messages"][-1]["content"] == extract.RETRY_PROMPT


def test_text_json_retry_can_be_disabled(monkeypatch):
    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return _resp('{"parties": ["Acme')

    monkeypatch.setattr(extract.ollama, "chat", fake_chat)
    result = extract.extract_from_text("contract text", json_retries=0)
    assert result["raw"] is None and result["error"]
    assert result["json_retries_used"] == 0
    assert len(calls) == 1


def test_text_gives_up_after_failed_retry(monkeypatch):
    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return _resp('{"parties": ["Acme')

    monkeypatch.setattr(extract.ollama, "chat", fake_chat)
    result = extract.extract_from_text("contract text", json_retries=1)
    assert result["raw"] is None and result["error"]
    assert result["json_retries_used"] == 1
    assert len(calls) == 2


def test_ollama_error_is_not_retried(monkeypatch):
    calls = []

    def fake_chat(**kwargs):
        calls.append(kwargs)
        raise RuntimeError("context length exceeded")

    monkeypatch.setattr(extract.ollama, "chat", fake_chat)
    result = extract.extract_from_text("contract text", json_retries=1)
    assert "context length" in result["error"]
    assert result["json_retries_used"] == 0
    assert len(calls) == 1


def test_images_retry_once_on_invalid_json(monkeypatch):
    calls = []
    replies = iter(["not json", json.dumps(VALID)])

    def fake_chat(**kwargs):
        calls.append(kwargs)
        return _resp(next(replies))

    monkeypatch.setattr(extract.ollama, "chat", fake_chat)
    result = extract.extract_from_images([b"png"], prompt="P2", json_retries=1)
    assert result["error"] is None
    assert result["json_retries_used"] == 1
    assert len(calls) == 2
    assert calls[0]["messages"][1]["images"] == [b"png"]
    assert calls[1]["messages"][0]["content"] == "P2"
