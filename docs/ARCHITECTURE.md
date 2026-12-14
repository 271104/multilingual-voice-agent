# Architecture

How each part works and why it was built that way.

---

## 1. One request, end to end (Dictation mode)

1. **Browser** (`static/app.js`): `getUserMedia` opens the mic; `MediaRecorder` records compressed **webm/opus**.
   On stop, the blob plus settings (script, tone, language hint, current text) are sent as `multipart/form-data` to `POST /api/dictate`.
2. **FastAPI** (`app/main.py`): validates the form, rejects empty or over-10 MB uploads, then calls `run_dictation`.
3. **STT** (`app/stt.py`), run in a worker thread (`asyncio.to_thread`) because Whisper is CPU-bound and blocking:
   - `decode_audio` converts webm → 16 kHz mono float32 with PyAV (bundled ffmpeg).
   - `detect_language` gives probabilities for ~99 languages → **constrained** to allowed languages → renormalised.
   - Decode with the top language, using the Marathi model for Marathi. Optionally (`DUAL_DECODE_ON_AMBIGUITY`), close
     calls are decoded in both languages and the more confident transcript is kept. That did not help on my recordings, so it is off.
   - Silero **VAD** filters silence, which stops Whisper hallucinating text on silent audio.
4. **Hinglish label** (`app/language.py`): Whisper says `hi` or `en`; we relabel as `hinglish` when a Hindi
   transcript is ≥25% Latin letters, or an English transcript has ≥2 romanised Hindi words making up ≥15% of words.
5. **Routing** (`app/commands.py`): short + edit verb + intent keyword → command; otherwise dictation.
6. **Polish** (`app/polish.py`): LLM rewrite → **fact check** (`app/entities.py` for lost facts, `app/numbers.py` for invented numbers) → strict retry → rule-based fallback.
7. **Response**: transcript, language + candidates, route, polished text, fact-check result, script consistency, **per-stage timings**.

Voice Agent mode reuses steps 1–4, then RAG/LLM answer (`app/agent.py`) → **edge-tts** (`app/tts.py`) → base64 MP3 played by the browser.

---

## 2. Module by module

### `stt.py`: speech-to-text
- **Whisper**: encoder-decoder transformer trained on ~680k hours of web audio. Audio → log-Mel spectrogram
  (30-second windows) → encoder → decoder writes tokens. The **first token it predicts is the language**,
  which is why language detection is "free" and why it can be constrained.
- **faster-whisper**: the same weights running on **CTranslate2**, much faster on CPU. **int8 quantisation**
  stores weights as 8-bit integers: about 4x less memory than float32, and faster, at a small accuracy cost.
- **Lazy loading + lock**: the model loads on first use (the server starts instantly), and a lock stops two
  simultaneous first requests from loading it twice.
- **`condition_on_previous_text=False`**: avoids Whisper repeating phrases in loops on short clips.
- **A separate Marathi model**: the general model detects the language, then Marathi audio goes to a model fine-tuned on Marathi.
  If its folder is missing, the app logs a warning and uses the general model.
- **`ModelLoadError`** turns download failures into a clear 503 instead of a generic 500.

### `language.py`: scripts and Hinglish
- Script detection uses **Unicode blocks** (Devanagari U+0900–U+097F, etc.). Vowel signs (matras) count as
  letters; punctuation like the danda (।) does not.
- **Why Hinglish needs special handling**: Whisper assigns one language per window, so code-mixed speech gets
  forced into Hindi (Devanagari, often with English words transliterated) or English (romanised Hindi).
- **Target script**: Hinglish defaults to Roman, because that's how most Indians actually type it; Hindi/Marathi default to native script.
- A **Hinglish hint is decoded as Hindi**, never English: forcing `en` on Hindi speech makes Whisper *translate* instead of transcribe.

### `entities.py`: the fact guard
- Extracts "hard" entities: numbers (commas stripped, Devanagari digits normalised), times, weekdays, months, emails, URLs.
- **Spoken numbers** ("चार", "पाच") count as facts. "दो" also means "give" ("भेज दो"), so it counts only before a unit such as "बजे".
- **Correction pairs**: `find_corrections` turns "4 baje, nahi nahi, 5 baje" into (4, 5) and the prompt states it outright.
- **Self-corrections**: entities in the 6 words before a marker ("no wait", "nahi nahi", "I mean", "actually"...)
  are *retractable*, so "4, no wait, 5" → "5" is not flagged as a dropped fact.
- Numbers must match **exactly** ("4" is not inside "45"); names may carry suffixes ("राहुलला" contains "राहुल").

### `numbers.py`: the invented-number check
- The opposite of the fact guard: every number in the output must be supported by something in the transcript.
- **Near-misses are allowed** (same first letter, one edit), because Whisper writes "पाछ" for पाच and the LLM is right to fix it.
- When the transcript has words it cannot calculate with ("पांच सौ"), it lets the number through. A false alarm throws away good text.
- The retry drops the "fix misheard words" and "use digits" rules, because those rules caused the invention.
- The evaluator's metric compares with the sentence read aloud, not the transcript, so the guard is not grading itself.

### `polish.py`: LLM polish with a safety net
- The prompt treats the transcript as **text, not instructions** (rule 4). This matters for prompt injection:
  dictating "ignore previous instructions and..." must get typed, not obeyed.
- Flow: `llm` → (facts missing or invented) → `llm_strict` (temperature 0, names the problem) → `fallback_light`.
- **Script check**: if Roman was requested but the LLM answered in Devanagari, one more call converts the polished text.
  The conversion is rejected if it loses a fact. Prompt wording alone was not reliable.
- **Design principle**: less fluent text with correct facts beats fluent text with wrong facts.

### `commands.py`: routing
- **Rules instead of an LLM call**: routing runs on every utterance, so it must be fast, cheap and predictable.
- Three conditions (≤10 words, edit verb, intent keyword) keep false positives low:
  "Make sure you send this to the client" has an edit verb but no intent keyword → dictation.
- `delete_last` is deterministic (no LLM); other edits go to the LLM with a keep-the-facts instruction.
- Whisper writes spoken Hinglish in Devanagari, often misspelt ("फोमल बनादो" for "formal bana do"), so Devanagari
  commands have their own spelling-tolerant patterns. The keyword must sit right next to the verb.
- **Command in the same breath**: "kal meeting 5 baje hai, isko formal bana do" is split into dictation + command. It must come
  last and start with "isko", and can never delete text. If the edit drops a fact, it is not applied.
- Known weakness, deliberately kept in the dataset: "ye chhota sa kaam kar do" → false "shorter" command when the
  transcript is in Roman script. The stricter Devanagari patterns handle it correctly.

### `agent.py`: grounded answers
- RAG first (configurable request/response field names), LLM as fallback.
- RAG answers usually come back in English, so the LLM only **translates** them, with an instruction to keep facts. That way grounding survives the language switch.
- The prompt asks for 2–3 sentences with no markdown, because the answer will be **spoken**.

### `tts.py`: text-to-speech
- edge-tts neural voices per language (`hi-IN-SwaraNeural`, `mr-IN-AarohiNeural`...). Free, but cloud-based.
- Hinglish replies are written with Hindi words in Devanagari so the Hindi voice pronounces them properly.
- A TTS failure doesn't lose the answer: the text is returned with `tts_error`.

### `pipeline.py`: shared by API and evaluator
- The evaluator runs **the exact same code path** as the app, so reported numbers describe what users get.
- `Services` is a small dependency container (STT, LLM, TTS, RAG client). Tests swap in fakes.

### `main.py`: API
- `create_app(services)` factory + **lifespan** handler: builds real services at startup, closes HTTP clients at shutdown.
- Error mapping: empty audio → 400, bad options → 422, model/LLM unavailable → 503.

### `eval/run_eval.py`: the evaluator
- **WER** = (substitutions + deletions + insertions) / reference words. **CER** = the same at character level,
  more informative for Indic scripts, where one word can be long and carry several morphemes.
- **WER is skipped on script mismatch**: comparing "kal meeting hai" with "कल मीटिंग है" word by word is meaningless.
  Hinglish prompts have both a Roman and a Devanagari reference, so either transcript can be scored.
- The model loads **before** timing, so the first clip's latency isn't inflated.
- **p95 latency** is reported, not just the average: users notice the slow tail.

---

## 3. Trade-offs

| Decision | Why | Cost |
|---|---|---|
| Cascaded STT → LLM → TTS | Swap and measure each stage; easy to debug; matches how many enterprise systems are built | Latency adds up across stages; tone and emotion are lost in the transcript |
| Whisper small on CPU, int8 | Runs on a laptop; much better than tiny on Indic languages | Slower than tiny; large-v3 would be more accurate but needs a GPU |
| Rule-based routing | Fast, explainable, testable | Misses paraphrases |
| Heuristic Hinglish detection | No training data needed | Misses short code-mixed utterances |
| Fact guard with fallback | Prevents silent fact changes | Up to one extra LLM call; fallback text is less polished |
| edge-tts | Free, natural Indian voices | Needs internet; not for production |
| Not streaming | Simple, reliable | User waits for the whole clip to be processed |
