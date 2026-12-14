import asyncio

import httpx

from app.agent import answer_question
from tests.conftest import FakeLLM


def rag_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_rag_answer_is_used_for_english():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.read() == b'{"question":"What is the leave policy?"}'
        return httpx.Response(200, json={"data": {"answer": "You get 24 paid leaves a year."}})

    result = asyncio.run(
        answer_question("What is the leave policy?", "en", FakeLLM(), rag_client(handler),
                        rag_url="http://rag/ask", rag_answer_field="data.answer")
    )
    assert (result.text, result.source) == ("You get 24 paid leaves a year.", "rag")


def test_rag_answer_is_translated_for_hindi():
    llm = FakeLLM("आपको साल में 24 छुट्टियाँ मिलती हैं।")
    handler = lambda request: httpx.Response(200, json={"answer": "You get 24 paid leaves a year."})
    result = asyncio.run(answer_question("छुट्टी कितनी है?", "hi", llm, rag_client(handler), rag_url="http://rag/ask"))
    assert result.source == "rag_translated"
    assert "Keep every fact" in llm.calls[0][0]


def test_rag_failure_falls_back_to_llm():
    handler = lambda request: httpx.Response(500)
    result = asyncio.run(
        answer_question("hello", "en", FakeLLM("Hi there!"), rag_client(handler), rag_url="http://rag/ask")
    )
    assert (result.text, result.source) == ("Hi there!", "llm")


def test_no_llm_configured():
    assert asyncio.run(answer_question("hello", "en", None)).source == "unavailable"


def test_llm_failure_says_why():
    limited = asyncio.run(answer_question("hello", "en", FakeLLM(fail=True, rate_limited=True)))
    assert "usage limit" in limited.text and limited.error == "boom"
    other = asyncio.run(answer_question("hello", "en", FakeLLM(fail=True)))
    assert "could not reach" in other.text and other.error == "boom"
