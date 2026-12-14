"""Voice Agent mode: answer a spoken question, from a RAG API if configured, else from the LLM.

Grounding matters: an LLM alone will answer confidently even when it does not know.
If RAG_API_URL points at a retrieval service (for example Enterprise-Agentic-RAG), the
answer comes from your documents. RAG answers usually come back in English, so the LLM
is then used only to translate them into the user's language, keeping the facts intact.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import httpx

from app.language import LANGUAGE_NAMES
from app.llm import LLMClient, LLMError

logger = logging.getLogger(__name__)


@dataclass
class AgentAnswer:
    text: str
    source: str  # "rag" | "rag_translated" | "llm" | "unavailable"
    error: str | None = None  # the real reason, shown in the UI


def _language_instruction(language_label: str) -> str:
    if language_label == "hinglish":
        return (
            "Reply in Hinglish (natural Hindi-English mix). Write Hindi words in Devanagari and "
            "English words in English, so a Hindi text-to-speech voice can read it."
        )
    name = LANGUAGE_NAMES.get(language_label, "English")
    return f"Reply only in {name}, in its native script."


def _dig(data: object, dotted_path: str) -> object:
    for key in dotted_path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


async def query_rag(
    client: httpx.AsyncClient, url: str, question: str, query_field: str, answer_field: str
) -> str | None:
    try:
        response = await client.post(url, json={query_field: question})
        response.raise_for_status()
        answer = _dig(response.json(), answer_field)
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("RAG request failed, falling back to LLM: %s", exc)
        return None
    return answer.strip() if isinstance(answer, str) and answer.strip() else None


async def answer_question(
    question: str,
    language_label: str,
    llm: LLMClient | None,
    rag_client: httpx.AsyncClient | None = None,
    rag_url: str = "",
    rag_query_field: str = "question",
    rag_answer_field: str = "answer",
) -> AgentAnswer:
    if rag_url and rag_client is not None:
        rag_answer = await query_rag(rag_client, rag_url, question, rag_query_field, rag_answer_field)
        if rag_answer:
            if language_label == "en" or llm is None:
                return AgentAnswer(rag_answer, "rag")
            system = (
                "Translate the answer below for a voice assistant. Keep every fact, number and name. "
                + _language_instruction(language_label)
                + " Output only the translation."
            )
            try:
                return AgentAnswer(await llm.complete(system, rag_answer), "rag_translated")
            except LLMError as exc:
                logger.error("Translation of RAG answer failed: %s", exc)
                return AgentAnswer(rag_answer, "rag", error=str(exc))

    if llm is None:
        return AgentAnswer("The language model is not configured. Please set GROQ_API_KEY.", "unavailable")

    system = (
        "You are a helpful voice assistant. Your reply will be spoken aloud, so answer in 2-3 short "
        "sentences with no markdown, lists or emojis. If you are not sure, say so. "
        + _language_instruction(language_label)
    )
    try:
        return AgentAnswer(await llm.complete(system, question, temperature=0.4, max_tokens=300), "llm")
    except LLMError as exc:
        logger.error("LLM failed: %s", exc)
        if exc.rate_limited:
            message = "Sorry, the language model's usage limit is reached. Please try again later."
        else:
            message = "Sorry, I could not reach the language model."
        return AgentAnswer(message, "unavailable", error=str(exc))
