import asyncio
import json

import httpx
import pytest

from app.language import script_consistency
from app.llm import GroqLLM, LLMError
from app.main import create_app
from app.polish import polish_transcript
from fastapi.testclient import TestClient
from tests.conftest import FakeLLM


def groq_with(handler, model="openai/gpt-oss-120b", effort="low") -> GroqLLM:
    llm = GroqLLM("key", model, "https://api.groq.com/openai/v1", reasoning_effort=effort)
    llm._client = httpx.AsyncClient(base_url="https://api.groq.com/openai/v1", transport=httpx.MockTransport(handler))
    return llm


def answer(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_reasoning_model_gets_effort_and_token_headroom():
    payload = GroqLLM("k", "openai/gpt-oss-120b", "http://x", reasoning_effort="low").build_payload("s", "u", 0.2, 512)
    assert payload["reasoning_effort"] == "low" and payload["max_tokens"] == 512 + 1024
    plain = GroqLLM("k", "some-other-model", "http://x", reasoning_effort="low").build_payload("s", "u", 0.2, 512)
    assert "reasoning_effort" not in plain and plain["max_tokens"] == 512


def test_retired_model_error_explains_itself():
    body = {"error": {"message": "The model `llama-3.3-70b-versatile` has been decommissioned", "code": "model_decommissioned"}}
    llm = groq_with(lambda request: httpx.Response(400, json=body), model="llama-3.3-70b-versatile")
    with pytest.raises(LLMError, match="model_decommissioned"):
        asyncio.run(llm.complete("s", "u"))


def test_think_tags_are_stripped():
    llm = groq_with(lambda request: answer("<think>user wants Hinglish</think>Kal meeting hai."))
    assert asyncio.run(llm.complete("s", "u")) == "Kal meeting hai."


def test_request_body_sent_to_groq():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return answer("ok")

    asyncio.run(groq_with(handler).complete("system prompt", "kal meeting hai"))
    assert seen["model"] == "openai/gpt-oss-120b"
    assert seen["messages"][1] == {"role": "user", "content": "kal meeting hai"}


def test_polish_reports_why_it_fell_back():
    result = asyncio.run(polish_transcript("kal meeting hai", "hinglish", "latin", "neutral", FakeLLM(fail=True)))
    assert result.strategy == "fallback_light" and result.error == "boom"


def test_llm_check_endpoint(make_services):
    with TestClient(create_app(make_services(llm=FakeLLM(fail=True)))) as client:
        assert client.get("/api/llm-check").json()["ok"] is False
    with TestClient(create_app(make_services(llm=FakeLLM("OK")))) as client:
        assert client.get("/api/llm-check").json()["ok"] is True


def test_leaked_urdu_letter_lowers_script_consistency():
    # Whisper wrote मीटिंग with an Urdu "ٹ" in the middle, as seen in a real test.
    assert script_consistency("मीٹिंग", "devanagari") < 1.0


def limited_llm(limited_models: set[str], fallback: str, status: int = 429):
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(json.loads(request.content)["model"])
        return httpx.Response(status, text="limit") if asked[-1] in limited_models else answer("ok")

    llm = groq_with(handler, model="openai/gpt-oss-120b")
    llm.fallback_model = fallback
    return llm, asked


def test_rate_limited_model_falls_back_to_the_second_model():
    llm, asked = limited_llm({"openai/gpt-oss-120b"}, "openai/gpt-oss-20b")
    assert asyncio.run(llm.complete("s", "u")) == "ok"
    assert asked == ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]


def test_no_fallback_when_turned_off_or_for_other_errors():
    for fallback, status in (("", 429), ("openai/gpt-oss-20b", 401)):
        llm, asked = limited_llm({"openai/gpt-oss-120b"}, fallback, status)
        with pytest.raises(LLMError):
            asyncio.run(llm.complete("s", "u"))
        assert asked == ["openai/gpt-oss-120b"]
