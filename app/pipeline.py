"""The two end-to-end pipelines. Shared by the API (app/main.py) and the evaluator (eval/run_eval.py),
so the numbers you report are measured on exactly the code that runs in the app.

Dictation:  audio -> STT -> code-mix label -> command? -> (edit previous text | polish + entity check)
Agent:      audio -> STT -> code-mix label -> RAG/LLM answer -> TTS
"""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass

import httpx

from app.agent import answer_question
from app.commands import CommandMatch, apply_command, detect_command, split_trailing_command
from app.config import Settings
from app.entities import facts_to_check, find_missing_entities
from app.language import LANGUAGE_NAMES, classify_code_mix, resolve_target_script, script_consistency
from app.llm import LLMClient, LLMError
from app.numbers import find_invented_numbers
from app.polish import polish_transcript
from app.stt import SpeechToTextEngine, Transcription
from app.timing import StageTimer
from app.tts import TTSEngine


@dataclass
class Services:
    settings: Settings
    stt: SpeechToTextEngine
    llm: LLMClient | None
    tts: TTSEngine | None
    rag_client: httpx.AsyncClient | None = None


async def _transcribe(services: Services, audio: bytes, language_hint: str | None, timer: StageTimer):
    # Hinglish is not a Whisper language. Decode it as Hindi: forcing "en" on Hindi speech
    # makes Whisper TRANSLATE into English instead of transcribing.
    whisper_hint = "hi" if language_hint == "hinglish" else (language_hint or None)
    with timer.stage("stt"):
        # Whisper is CPU-bound and blocking; run it in a worker thread so the event loop stays free.
        result: Transcription = await asyncio.to_thread(services.stt.transcribe, audio, whisper_hint)
    label = "hinglish" if language_hint == "hinglish" else classify_code_mix(result.text, result.language)
    return result, label


def _stt_fields(result: Transcription, label: str) -> dict:
    return {
        "transcript": result.text,
        "language": label,
        "language_name": LANGUAGE_NAMES.get(label, label),
        "whisper_language": result.language,
        "language_probability": result.language_probability,
        "candidates": [{"language": lang, "probability": prob} for lang, prob in result.candidates],
        "raw_top_language": result.raw_top_language,
        "dual_decoded": result.dual_decoded,
        "stt_model": result.model,
        "audio_seconds": result.duration_s,
    }


async def _apply_trailing(
    intent: str, text: str, llm: LLMClient | None, error: str | None
) -> tuple[str, str | None]:
    """Run a command spoken at the end of a dictation. Never lose the dictated text or its facts."""
    try:
        edited = await apply_command(intent, text, llm)
    except LLMError as exc:
        return text, str(exc)
    lost = find_missing_entities(text, edited)
    if lost:
        return text, f"The '{intent}' edit dropped {', '.join(lost)}, so it was not applied."
    invented = find_invented_numbers(text, edited)
    if invented:
        return text, f"The '{intent}' edit made up {', '.join(invented)}, so it was not applied."
    return edited, error


async def run_dictation(
    services: Services,
    audio: bytes,
    target_script: str = "auto",
    tone: str = "neutral",
    language_hint: str | None = None,
    previous_text: str = "",
) -> dict:
    timer = StageTimer()
    result, label = await _transcribe(services, audio, language_hint, timer)
    response = {"mode": "dictation", **_stt_fields(result, label)}

    # Look for a trailing command first. A short "kal meeting hai, isko formal bana do" also passes the
    # whole-utterance command test, and would lose the dictated sentence.
    dictated, trailing_intent = split_trailing_command(result.text)
    command = CommandMatch(False) if trailing_intent else detect_command(result.text)
    response.update(is_command=command.is_command, intent=command.intent, trailing_command=None, checked_facts=[],
                    invented_numbers=[])

    if command.is_command:
        with timer.stage("command"):
            output = await apply_command(command.intent or "", previous_text, services.llm)
        response.update(
            inserted_text="",
            output_text=output,
            polish_strategy="command",
            missing_entities=[],
            llm_error=None,
            target_script=None,
            script_consistency=None,
        )
    else:
        script = resolve_target_script(target_script, label)
        with timer.stage("polish"):
            polished = await polish_transcript(dictated, label, script, tone, services.llm)
        text = polished.text
        if trailing_intent:
            with timer.stage("command"):
                text, polished.error = await _apply_trailing(trailing_intent, text, services.llm, polished.error)
        translated = trailing_intent is not None and trailing_intent.startswith("translate_")
        output = f"{previous_text.rstrip()} {text}".strip() if previous_text.strip() else text
        response.update(
            trailing_command=trailing_intent,
            checked_facts=facts_to_check(dictated),
            inserted_text=text,
            output_text=output,
            polish_strategy=polished.strategy,
            missing_entities=polished.missing_entities,
            invented_numbers=polished.invented_numbers,
            llm_error=polished.error,
            target_script=None if translated else script,  # a translation picks its own script
            script_consistency=None if translated else round(script_consistency(text, script), 3),
        )

    response["timings_ms"] = timer.as_dict()
    return response


async def run_agent(services: Services, audio: bytes, language_hint: str | None = None) -> dict:
    timer = StageTimer()
    result, label = await _transcribe(services, audio, language_hint, timer)
    response = {"mode": "agent", **_stt_fields(result, label)}

    settings = services.settings
    with timer.stage("llm"):
        answer = await answer_question(
            result.text,
            label,
            services.llm,
            rag_client=services.rag_client,
            rag_url=settings.rag_api_url,
            rag_query_field=settings.rag_query_field,
            rag_answer_field=settings.rag_answer_field,
        )
    response.update(answer=answer.text, source=answer.source, llm_error=answer.error, audio_b64=None, audio_mime=None)

    if services.tts is not None and settings.tts_enabled:
        try:
            with timer.stage("tts"):
                audio_out = await services.tts.synthesize(answer.text, label)
            response["audio_b64"] = base64.b64encode(audio_out).decode("ascii")
            response["audio_mime"] = getattr(services.tts, "mime_type", "audio/mpeg")
        except Exception as exc:  # TTS is a network service; a failure should not lose the text answer
            response["tts_error"] = str(exc)

    response["timings_ms"] = timer.as_dict()
    return response
