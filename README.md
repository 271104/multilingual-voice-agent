# Multilingual Voice Agent: faithful Hinglish dictation

Voice typing and voice Q&A for Indian users: **English, Hindi, Marathi, Hinglish** and 5 more Indian languages.
Built to tackle three problems that AI dictation tools still get wrong:

1. **Wrong language.** Whisper confuses Marathi with Hindi and has no label at all for Hinglish.
2. **Wrong facts.** The LLM "polish" step can quietly rewrite *"pay 4,500 by Friday"* as *"pay the amount soon"*.
3. **Commands typed as text.** Saying *"isko formal bana do"* should edit your message, not get typed into it.

Tested on a small, self-recorded, labelled audio dataset, including what did not work (see [Results](#results)).

```
 Browser mic ──► FastAPI ──► faster-whisper ──► constrained language detection ──► Hinglish detection
  (webm/opus)                 (int8, CPU)        (supported languages only)        (script + word cues)
                                                                                           │
                       ┌───────────────────────────────────────────────────────────────────┤
                       ▼                                                                   ▼
               Command? ("isko formal bana do")                                  Dictation
               └► edit previous text (LLM)                         └► Groq polish ─► fact check ─► retry / safe fallback
                                                                                           │
 Voice Agent mode: transcript ─► RAG API (optional) or Groq ─► translate if needed ─► edge-tts ─► spoken reply
```

## Features

| | |
|---|---|
| **Dictation mode** | Fillers removed, self-corrections applied ("4, nahi nahi, 5" → "5"), output in Roman or native script, tone control |
| **Fact guard** | Numbers, times, dates, emails and URLs must survive the LLM polish; otherwise strict retry, then a rule-based fallback |
| **Voice commands** | Formal / casual / shorter / translate / delete-last, in English and Hinglish (Roman or Devanagari transcripts) |
| **Voice Agent mode** | Spoken Q&A in the user's language, grounded in your RAG API when `RAG_API_URL` is set |
| **Dataset Recorder** | Record labelled clips in the browser → `eval/clips/` + `eval/dataset.csv` |
| **Evaluator** | Language accuracy, WER/CER, routing accuracy, fact preservation, self-correction accuracy, script consistency, latency p50/p95, Whisper tiny vs small |
| **Engineering** | Per-stage latency timings, 143 offline tests, Dockerfile, `.env` config |

## Quick start (Windows)

You need **Python 3.11** (3.10–3.12 also work) and an internet connection for the first run.

```powershell
cd multilingual-voice-agent
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install -r requirements-dev.txt
copy .env.example .env               # then open .env and paste your GROQ_API_KEY
pytest -q                            # 143 tests, all offline
uvicorn app.main:app --reload --port 8000
```

**Optional, for much better Marathi** (about 1 GB download, run once):

```bash
pip install torch transformers
python scripts/get_marathi_model.py
```

Open **http://localhost:8000**. Use `localhost`: browsers block the microphone on plain-HTTP LAN addresses.

**First request is slow**: Whisper downloads its model (tiny ≈ 75 MB, small ≈ 480 MB). Set `PRELOAD_MODEL=true` to load it at startup instead.
A Hugging Face "symlinks" warning on Windows is harmless; set `HF_HUB_DISABLE_SYMLINKS_WARNING=1` to hide it.
No separate ffmpeg install is needed: PyAV bundles its own.

**Git Bash on Windows:**

```bash
py -3.11 -m venv .venv
source .venv/Scripts/activate
export PYTHONUTF8=1                  # print Devanagari correctly in Git Bash
pip install -r requirements-dev.txt
cp .env.example .env
pytest -q
uvicorn app.main:app --reload --port 8000
```

macOS / Linux: same steps, with `python3 -m venv .venv && source .venv/bin/activate` and `cp .env.example .env`.

## Build the dataset and evaluate

1. Open the **Dataset Recorder** tab, enter your name, and read the 36 prompts in `eval/prompts.csv`
   (English, Hindi, Marathi, Hinglish, self-corrections, commands and command look-alikes).
   Ask 2–3 friends to record too: different voices and accents make the numbers meaningful.
2. Run the evaluator:

```powershell
python eval/run_eval.py --models tiny,small            # full pipeline (uses Groq)
python eval/run_eval.py --models tiny,small --no-llm   # STT + routing only
python eval/run_eval.py --models small --use-hints     # upper bound: true language given
```

3. Paste `eval/results/summary.md` into the Results section below. Per-clip details are in `eval/results/<model>.csv`.

Recording tips: speak naturally rather than reading robotically; record in a normal room, not a silent studio; say numbers the way you normally would.

> `eval/clips/` and `eval/dataset.csv` are git-ignored because they contain people's voices.
> Only publish them if every speaker agrees.

## Results

One speaker, 36 clips, laptop CPU (int8). Small numbers, so read them as early findings, not a benchmark.

| Speech-to-text | tiny | small |
|---|---|---|
| WER / CER, English (14 clips) | 9.8% / 5.2% | **4.5% / 2.7%** |
| WER / CER, Hindi (5) | not comparable (wrote Roman) | **33.1% / 9.9%** |
| WER / CER, Marathi (5) | not comparable (wrote Roman) | **95.0% / 36.8%** |
| WER / CER, Hinglish (12) | 71.5% / 32.8% | **50.1% / 19.9%** |
| Language correct, Whisper alone (24 non-Hinglish clips) | 18/24 | **23/24** |
| Hinglish labelled as Hinglish | 11/12, but also 5/5 Hindi clips | 0/12 |
| Command routing | 34/36 | **35/36** |
| STT latency p50 / p95 | **0.5 s / 1.5 s** | 2.6 s / 3.0 s |

| Marathi only (5 clips) | Whisper small | + Marathi model |
|---|---|---|
| WER / CER, language detected automatically | 95.0% / 36.8% | **52.7% / 16.6%** |
| WER / CER, Marathi chosen in the dropdown | 95.0% / 36.8% | **47.0% / 11.1%** |

| Full app (small + Marathi model + gpt-oss-120b) | |
|---|---|
| Expected facts in the final text | 13/16 |
| Self-corrections applied | 3/5 (English 3/3, Hinglish 0/2) |
| Clips containing a number nobody said | 1/36 (2/36 before the invented-number check) |
| End-to-end latency p50 / p95 | 4.7 s / 6.1 s (3.4 s / 4.4 s in an earlier run: laptop speed varies) |

**What I learned**

- **Dual decode did not help, so it is off by default.** Transcribing close calls in both languages and keeping the more
  confident result ran 8 times, fixed nothing, and turned 2 correct languages into wrong ones. Turning it off cut p95 STT
  latency for `small` from 4.4 s to 3.0 s.
- **For Marathi, training data mattered more than model size.** Even with the language given, Whisper small got 95% of words
  wrong. A same-size model fine-tuned on Marathi ([steja/whisper-small-marathi](https://huggingface.co/steja/whisper-small-marathi))
  halved that and beat the much larger Whisper large-v3-turbo (68.5%). Converting it to int8 with CTranslate2 made it as fast as
  the original small model. It only runs when the language is detected as Marathi, which failed on 1 of 5 clips.
- **The LLM can invent facts.** Whisper misheard "time pe" and the polish step wrote "10 pe". The guard only
  checked for lost facts, so I added a check for invented numbers (`app/numbers.py`). On the saved outputs of that run it flags
  this clip and raises no false alarms, including on two misspelt numbers the LLM had repaired correctly. In the
  final run it turned "10 pe" back into "time pe".

Known baseline failure, kept in the dataset on purpose: `neg03` ("ye chhota sa kaam kar do please") is wrongly
routed as a "make shorter" command by the rule-based router.

## Connect a RAG API (Voice Agent mode)

Set in `.env`:

```
RAG_API_URL=http://localhost:8001/query
RAG_QUERY_FIELD=question     # request body: {"question": "..."}
RAG_ANSWER_FIELD=answer      # response: {"answer": "..."}  (dotted paths like data.answer work)
```

If the RAG call fails, the agent falls back to Groq. RAG answers in English are translated into the user's language with an instruction to keep every fact.

## Docker

```bash
docker build -t voice-agent .
docker run -p 8000:8000 --env-file .env -v whisper-models:/models voice-agent
```

## Configuration

All settings live in `.env` (see `.env.example`): Whisper size/device/compute type, allowed languages,
ambiguity margin, Groq model, RAG endpoint and fields, TTS on/off.

## Project structure

```
app/
  main.py        FastAPI routes, dependency wiring, error handling
  pipeline.py    dictation and agent pipelines (shared by API and evaluator)
  stt.py         faster-whisper + constrained language detection (dual decode optional, off)
  language.py    script detection, Hinglish detection, target script
  polish.py      LLM polish with fact guard, retry and fallback
  numbers.py     invented-number check
  entities.py    fact extraction and self-correction handling
  commands.py    command vs dictation routing, command execution
  agent.py       RAG / LLM answering, translation
  tts.py         edge-tts voices per language
  llm.py         Groq client (OpenAI-compatible, plain httpx)
  dataset.py     dataset recorder storage
  timing.py      per-stage latency timer
static/          vanilla JS frontend
scripts/         get_marathi_model.py (optional Marathi model)
eval/            prompts.csv, run_eval.py, clips/, results/
tests/           143 offline tests (fake Whisper / LLM / TTS)
docs/ARCHITECTURE.md   design decisions and trade-offs
```

## Limitations and future work

- **Not streaming.** The full clip is transcribed after you stop speaking. Next step: streaming STT with VAD-based endpointing.
- **No barge-in** in Voice Agent mode (you can't interrupt the spoken reply).
- **Rule-based command router**: fast and transparent, but it misses paraphrases (see `neg03`). A small classifier trained on recorded commands would be the next step.
- **No Marathi voice commands** yet; commands work in English, Hindi and Hinglish.
- **Fact checks on voice edits are partial.** A command at the end of a dictation is checked; a separate command clip relies on the prompt.
- **Self-corrections can still fail.** Corrections are found by code and passed to the LLM, which applied them in 39 of 40
  runs (5 sentences, 8 runs each, replayed transcripts). This is a small check, not a benchmark.
- **Hinglish detection is heuristic** (script ratio + common romanised Hindi words). It misses short code-mixed phrases.
- **Fact guard covers "hard" entities** (numbers, times, dates, emails, URLs). Names are only checked when listed in the dataset's `must_keep`.
- **Spoken number words are covered only from 1 to 12** (चार, पाच, बारह...). Compounds such as "पांच सौ" (500) and
  "साढ़े चार" (4:30) are skipped rather than checked wrongly. "एक" and "दो" count only before a unit.
- **Some mishearings are listed in the prompt** ("बची" for "बजे"), based on real recordings. Others will get through.
- **Only invented numbers are caught**, not invented names: "Report" became "Revolut" in one clip.
- **edge-tts is a cloud service**: it needs internet and is not meant for production use.
