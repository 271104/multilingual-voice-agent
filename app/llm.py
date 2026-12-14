"""Minimal async client for Groq's OpenAI-compatible chat completions API.

Written with plain httpx instead of an SDK, so it is obvious what goes over the wire,
and any OpenAI-compatible provider can be swapped in by changing GROQ_BASE_URL.
"""

from __future__ import annotations

import logging
import re
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

# Some reasoning models (e.g. Qwen) put their thinking inside <think> tags in the answer itself.
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    def __init__(self, message: str, retry_after_s: float | None = None, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited
        self.retry_after_s = retry_after_s  # set when the API rate-limits us and says how long to wait


def _retry_after(response: httpx.Response) -> float | None:
    if response.status_code != 429:
        return None
    try:
        return float(response.headers.get("retry-after", ""))
    except ValueError:
        return None


class LLMClient(Protocol):
    async def complete(
        self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 512
    ) -> str: ...


def _is_reasoning_model(model: str) -> bool:
    return model.startswith("openai/gpt-oss")


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        timeout_s: float = 30.0,
        reasoning_effort: str = "",
        fallback_model: str = "",
    ) -> None:
        if not api_key:
            raise LLMError("GROQ_API_KEY is not set")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.fallback_model = fallback_model  # used only while `model` is rate-limited
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )

    def build_payload(
        self, system: str, user: str, temperature: float, max_tokens: int, model: str | None = None
    ) -> dict:
        model = model or self.model
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if _is_reasoning_model(model):
            # Reasoning tokens count against max_tokens, so leave headroom or the answer gets cut off.
            payload["max_tokens"] = max_tokens + 1024
            if self.reasoning_effort:
                payload["reasoning_effort"] = self.reasoning_effort
        return payload

    async def complete(
        self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 512
    ) -> str:
        try:
            return await self._request(self.build_payload(system, user, temperature, max_tokens))
        except LLMError as exc:
            if not exc.rate_limited or not self.fallback_model:
                raise
            logger.warning("%s is rate-limited, using %s for this request", self.model, self.fallback_model)
        # Groq counts each model's limit separately, so a second model keeps the app usable.
        return await self._request(self.build_payload(system, user, temperature, max_tokens, self.fallback_model))

    async def _request(self, payload: dict) -> str:
        try:
            response = await self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            raise LLMError(f"Could not reach the LLM API: {exc}") from exc
        if response.status_code != 200:
            # Groq explains the problem in the body (e.g. "model_decommissioned", "invalid_api_key").
            raise LLMError(
                f"LLM API returned {response.status_code}: {response.text[:300]}",
                _retry_after(response),
                rate_limited=response.status_code == 429,
            )
        content = response.json()["choices"][0]["message"].get("content") or ""
        content = _THINK_RE.sub("", content).strip()
        if not content:
            raise LLMError("LLM returned an empty answer (try a higher max_tokens or lower reasoning effort).")
        return content

    async def aclose(self) -> None:
        await self._client.aclose()
