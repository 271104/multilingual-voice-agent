"""FastAPI entry point.

Run locally:   uvicorn app.main:app --reload --port 8000
Then open:     http://localhost:8000   (the mic only works on localhost or HTTPS)
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import Settings, get_settings
from app.dataset import load_prompts, recorded_prompt_ids, save_clip
from app.llm import GroqLLM, LLMError
from app.pipeline import Services, run_agent, run_dictation
from app.stt import EmptyAudioError, ModelLoadError, WhisperSTT, create_stt
from app.tts import EdgeTTS

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("voice-agent")

ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "static"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # ~10 MB is several minutes of opus audio
TARGET_SCRIPTS = {"auto", "latin", "native"}
TONES = {"neutral", "professional", "casual"}


def build_services(settings: Settings) -> Services:
    llm = None
    if settings.groq_api_key:
        llm = GroqLLM(settings.groq_api_key, settings.groq_model, settings.groq_base_url, settings.llm_timeout_s,
            settings.groq_reasoning_effort, settings.groq_fallback_model)
    else:
        logger.warning("GROQ_API_KEY not set: dictation uses rule-based clean-up, agent mode is disabled.")
    return Services(
        settings=settings,
        stt=create_stt(settings),
        llm=llm,
        tts=EdgeTTS() if settings.tts_enabled else None,
        rag_client=httpx.AsyncClient(timeout=settings.rag_timeout_s) if settings.rag_api_url else None,
    )


def create_app(services: Services | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = services or build_services(get_settings())
        svc: Services = app.state.services
        if svc.settings.preload_model and isinstance(svc.stt, WhisperSTT):
            await asyncio.to_thread(svc.stt.preload)  # load now instead of on the first request
        yield
        if svc.rag_client is not None:
            await svc.rag_client.aclose()
        if hasattr(svc.llm, "aclose"):
            await svc.llm.aclose()

    app = FastAPI(title="Multilingual Voice Agent", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    def get_services(request: Request) -> Services:
        return request.app.state.services

    async def read_audio(audio: UploadFile) -> bytes:
        data = await audio.read()
        if not data:
            raise HTTPException(400, "Empty audio upload.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "Audio file too large.")
        return data

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/health")
    async def health(request: Request) -> dict:
        svc = get_services(request)
        stt = svc.stt
        return {
            "status": "ok",
            "whisper_model": getattr(stt, "model_size", "custom"),
            "allowed_languages": svc.settings.allowed_languages,
            "llm": svc.llm is not None,
            "tts": svc.tts is not None,
            "rag": bool(svc.settings.rag_api_url),
        }

    @app.get("/api/llm-check")
    async def llm_check(request: Request) -> dict:
        """Make one tiny real LLM call, so a wrong key or a retired model shows up immediately."""
        svc = get_services(request)
        model = svc.settings.groq_model
        if svc.llm is None:
            return {"ok": False, "model": model, "error": "GROQ_API_KEY is not set"}
        try:
            await svc.llm.complete("Reply with the single word OK.", "ping", temperature=0.0, max_tokens=5)
        except LLMError as exc:
            return {"ok": False, "model": model, "error": str(exc)}
        return {"ok": True, "model": model, "error": None}

    @app.post("/api/dictate")
    async def dictate(
        request: Request,
        audio: UploadFile = File(...),
        target_script: str = Form("auto"),
        tone: str = Form("neutral"),
        language_hint: str = Form(""),
        previous_text: str = Form(""),
    ) -> dict:
        if target_script not in TARGET_SCRIPTS:
            raise HTTPException(422, f"target_script must be one of {sorted(TARGET_SCRIPTS)}")
        if tone not in TONES:
            raise HTTPException(422, f"tone must be one of {sorted(TONES)}")
        data = await read_audio(audio)
        try:
            return await run_dictation(
                get_services(request), data, target_script, tone, language_hint or None, previous_text
            )
        except EmptyAudioError as exc:
            raise HTTPException(400, str(exc)) from exc
        except (LLMError, ModelLoadError) as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.post("/api/agent")
    async def agent(request: Request, audio: UploadFile = File(...), language_hint: str = Form("")) -> dict:
        data = await read_audio(audio)
        try:
            return await run_agent(get_services(request), data, language_hint or None)
        except EmptyAudioError as exc:
            raise HTTPException(400, str(exc)) from exc
        except ModelLoadError as exc:
            raise HTTPException(503, str(exc)) from exc

    @app.get("/api/prompts")
    async def prompts(request: Request) -> list[dict]:
        return load_prompts(ROOT / get_services(request).settings.eval_dir)

    @app.get("/api/dataset/recorded")
    async def recorded(request: Request, speaker: str) -> list[str]:
        return recorded_prompt_ids(ROOT / get_services(request).settings.eval_dir, speaker)

    @app.post("/api/dataset/clip")
    async def record_clip(
        request: Request,
        audio: UploadFile = File(...),
        prompt_id: str = Form(...),
        speaker: str = Form(...),
    ) -> dict:
        eval_dir = ROOT / get_services(request).settings.eval_dir
        prompt = next((p for p in load_prompts(eval_dir) if p["id"] == prompt_id), None)
        if prompt is None:
            raise HTTPException(404, f"Unknown prompt id {prompt_id}")
        data = await read_audio(audio)
        content_type = audio.content_type or ""
        extension = "ogg" if "ogg" in content_type else "mp4" if "mp4" in content_type else "webm"
        clip = save_clip(eval_dir, prompt, speaker, data, extension)
        return {"saved": clip}

    return app


app = create_app()
