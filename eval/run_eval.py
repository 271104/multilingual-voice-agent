"""Evaluate the dictation pipeline on your recorded dataset.

    python eval/run_eval.py --models tiny,small
    python eval/run_eval.py --models small --no-llm        # STT + routing only, no Groq calls
    python eval/run_eval.py --models small --use-hints     # pass the true language (upper bound)

Reads  eval/dataset.csv + eval/clips/   (create them with the app's "Dataset Recorder" tab)
Writes eval/results/<model>.csv         (one row per clip)
       eval/results/summary.md          (tables to paste into your README)
       eval/results/summary.json

Metrics
  language accuracy     predicted label (incl. "hinglish") == true label
  unconstrained acc.    Whisper's raw top language == true label (monolingual clips only):
                        the baseline that constrained detection is compared against
  WER / CER             raw transcript vs what was actually said. Hinglish has two references, Roman and
                        Devanagari (spoken_devanagari in prompts.csv), and the one in the transcript's
                        script is used. Skipped when no reference is in that script, because comparing
                        "kal meeting hai" with "कल मीटिंग है" word by word is meaningless.
  LLM failures          clips where Groq could not be used. Anything above 0 means the LLM metrics
                        partly measure the rule-based fallback, so re-run before quoting them.
  routing accuracy      command vs dictation decided correctly
  fact preservation     every must_keep item survives in the final text
  numbers not spoken    clips whose final text has a number the speaker did not say. Compared with the
                        sentence that was read aloud, NOT with the transcript the guard uses, so the
                        guard is not grading itself. Includes numbers Whisper itself misheard.
  self-correction acc.  must_keep present AND retracted must_drop items gone
  script consistency    share of letters in the target script
  latency               p50 / p95 per stage, in ms
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import jiwer  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.entities import contains_number, normalize_digits  # noqa: E402
from app.language import dominant_script  # noqa: E402
from app.llm import GroqLLM, LLMError  # noqa: E402
from app.numbers import find_invented_numbers  # noqa: E402
from app.pipeline import Services, run_dictation  # noqa: E402
from app.stt import EmptyAudioError, create_stt  # noqa: E402

# Commands need existing text to act on.
SAMPLE_PREVIOUS_TEXT = "Hi team, the report will be ready by Friday. Please review it before the call."


# ---------------------------------------------------------------- text helpers
def normalize_for_wer(text: str) -> str:
    text = unicodedata.normalize("NFC", normalize_digits(text)).lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # "12,500" -> "12500", so number formatting isn't an "error"
    # Drop punctuation and symbols (., ! ? । ₹ ...) but keep letters, vowel signs (matras) and digits.
    text = "".join(" " if unicodedata.category(ch)[0] in {"P", "S"} else ch for ch in text)
    return " ".join(text.split())


def error_rates(reference: str, hypothesis: str) -> tuple[float | None, float | None, bool]:
    """Return (wer, cer, script_mismatch)."""
    ref, hyp = normalize_for_wer(reference), normalize_for_wer(hypothesis)
    if not ref:
        return None, None, False
    if dominant_script(ref) != dominant_script(hyp):
        return None, None, True
    return jiwer.wer(ref, hyp), jiwer.cer(ref, hyp), False


def pick_reference(row: dict, transcript: str) -> str:
    """The Devanagari reference if Whisper wrote Devanagari and we have one, otherwise the normal one."""
    devanagari = row.get("spoken_devanagari") or ""
    return devanagari if devanagari and dominant_script(transcript) == "devanagari" else row["spoken_text"]


def split_items(cell: str) -> list[str]:
    return [item.strip() for item in (cell or "").split(";") if item.strip()]


def contains_item(text: str, item: str) -> bool:
    normalized_item = normalize_digits(item).replace(",", "").lower()
    if normalized_item.replace(".", "").isdigit():
        return contains_number(text, normalized_item)  # exact number match: "4" is not in "45"
    return normalized_item in normalize_digits(text).lower()


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(pct / 100 * (len(ordered) - 1))))
    return round(ordered[index], 1)


def mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


# ---------------------------------------------------------------- evaluation
MAX_RATE_LIMIT_WAIT_S = 90


class PatientLLM:
    """Waits out Groq's rate limit, so a busy minute does not turn into fallback output in the scores."""

    def __init__(self, llm) -> None:
        self._llm = llm
        self.waited_ms = 0.0  # subtracted from the latency numbers

    async def complete(self, system: str, user: str, temperature: float = 0.2, max_tokens: int = 512) -> str:
        while True:
            started = time.perf_counter()
            try:
                return await self._llm.complete(system, user, temperature=temperature, max_tokens=max_tokens)
            except LLMError as exc:
                if "per day" in str(exc):  # carrying on would score the fallback instead of the LLM
                    sys.exit("\nStopped: Groq's daily token limit is used up, so no results were saved. Try again tomorrow.")
                if exc.retry_after_s is None or exc.retry_after_s > MAX_RATE_LIMIT_WAIT_S:
                    raise  # a real error, or the daily limit: waiting will not help
                await asyncio.sleep(exc.retry_after_s + 0.5)
                self.waited_ms += (time.perf_counter() - started) * 1000

    async def aclose(self) -> None:
        await self._llm.aclose()


async def evaluate_model(
    model: str, rows: list[dict], clips_dir: Path, use_llm: bool, use_hints: bool, use_marathi_model: bool = True
) -> list[dict]:
    settings = get_settings()
    stt = create_stt(settings, model, use_marathi_model)
    llm = None
    if use_llm and settings.groq_api_key:
        llm = GroqLLM(settings.groq_api_key, settings.groq_model, settings.groq_base_url, settings.llm_timeout_s,
            settings.groq_reasoning_effort)
        llm = PatientLLM(llm)
    services = Services(settings=settings, stt=stt, llm=llm, tts=None)

    print(f"\n=== Whisper {model} | LLM {'on' if llm else 'off'} | hints {'on' if use_hints else 'off'} ===")
    stt.preload()  # load before timing, so the first clip's latency isn't inflated by model loading

    results = []
    for i, row in enumerate(rows, 1):
        clip_path = clips_dir / row["clip"]
        if not clip_path.exists():
            print(f"  [skip] missing {clip_path.name}")
            continue
        expected_command = row["is_command"] == "1"
        if llm is not None:
            llm.waited_ms = 0.0
        try:
            out = await run_dictation(
                services,
                clip_path.read_bytes(),
                target_script=row["target_script"] or "auto",
                tone="neutral",
                language_hint=row["language"] if use_hints else None,
                # Without an LLM, commands can't be executed, only routed: pass no text to edit.
                previous_text=SAMPLE_PREVIOUS_TEXT if (expected_command and llm) else "",
            )
        except (EmptyAudioError, LLMError) as exc:
            print(f"  [skip] {row['clip']}: {exc}")
            continue

        waited_ms = llm.waited_ms if llm is not None else 0.0
        polish_ms = out["timings_ms"].get("polish", out["timings_ms"].get("command", ""))
        wer, cer, mismatch = error_rates(pick_reference(row, out["transcript"]), out["transcript"])
        must_keep, must_drop = split_items(row["must_keep"]), split_items(row["must_drop"])
        final_text = out["inserted_text"]
        is_monolingual = row["language"] != "hinglish"

        result = {
            "clip": row["clip"],
            "speaker": row.get("speaker", ""),
            "category": row["category"],
            "true_language": row["language"],
            "predicted_language": out["language"],
            "language_correct": out["language"] == row["language"],
            "raw_top_language": out["raw_top_language"],
            "unconstrained_correct": (out["raw_top_language"] == row["language"]) if is_monolingual else "",
            "dual_decoded": out["dual_decoded"],
            "stt_model": out["stt_model"],
            "transcript": out["transcript"],
            "wer": "" if wer is None else round(wer, 4),
            "cer": "" if cer is None else round(cer, 4),
            "script_mismatch": mismatch,
            "expected_command": expected_command,
            "predicted_command": out["is_command"],
            "routing_correct": out["is_command"] == expected_command,
            "final_text": final_text,
            "ideal_output": row["ideal_output"],
            "polish_strategy": out["polish_strategy"],
            "llm_dropped": ";".join(out["missing_entities"]),
            "llm_invented": ";".join(out["invented_numbers"]),  # first LLM attempt, caught by the guard
            "numbers_not_spoken": ";".join(find_invented_numbers(row["spoken_text"], final_text)),
            "facts_kept": all(contains_item(final_text, item) for item in must_keep) if must_keep and not out["is_command"] else "",
            "self_correction_ok": (
                all(contains_item(final_text, i) for i in must_keep)
                and not any(contains_item(final_text, i) for i in must_drop)
            ) if must_drop and not out["is_command"] else "",
            "script_consistency": out["script_consistency"] if out["script_consistency"] is not None else "",
            "stt_ms": out["timings_ms"].get("stt", ""),
            "polish_ms": polish_ms if polish_ms == "" else round(polish_ms - waited_ms, 1),
            "total_ms": round(out["timings_ms"]["total"] - waited_ms, 1),
            "llm_error": out["llm_error"] or "",
        }
        results.append(result)
        flag = "✓" if result["language_correct"] else "✗"
        print(f"  [{i}/{len(rows)}] {flag} {row['clip']}: {row['language']} → {out['language']} | {out['transcript'][:60]}")

    if llm is not None:
        await llm.aclose()
    return results


def summarize(results: list[dict]) -> dict:
    def rate(key: str, subset: list[dict] | None = None) -> float | None:
        values = [r[key] for r in (subset if subset is not None else results) if r[key] != ""]
        return round(sum(bool(v) for v in values) / len(values), 3) if values else None

    by_category: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_category[r["category"]].append(r)

    wer_by_lang: dict[str, list[float]] = defaultdict(list)
    cer_by_lang: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r["wer"] != "":
            wer_by_lang[r["true_language"]].append(r["wer"])
            cer_by_lang[r["true_language"]].append(r["cer"])

    confusion = Counter((r["true_language"], r["predicted_language"]) for r in results)
    stt_ms = [r["stt_ms"] for r in results if r["stt_ms"] != ""]
    total_ms = [r["total_ms"] for r in results]

    return {
        "clips": len(results),
        "language_accuracy": rate("language_correct"),
        "unconstrained_accuracy": rate("unconstrained_correct"),
        "accuracy_by_category": {c: rate("language_correct", rs) for c, rs in sorted(by_category.items())},
        "wer_by_language": {k: mean(v) for k, v in sorted(wer_by_lang.items())},
        "cer_by_language": {k: mean(v) for k, v in sorted(cer_by_lang.items())},
        "script_mismatches": sum(1 for r in results if r["script_mismatch"]),
        "routing_accuracy": rate("routing_correct"),
        "fact_preservation": rate("facts_kept"),
        "self_correction_accuracy": rate("self_correction_ok"),
        "llm_failures": sum(1 for r in results if r.get("llm_error")),
        "llm_dropped_facts_clips": sum(1 for r in results if r["llm_dropped"]),
        "llm_invented_clips": sum(1 for r in results if r.get("llm_invented")),
        "numbers_not_spoken_clips": sum(1 for r in results if r.get("numbers_not_spoken")),
        "script_consistency": mean([r["script_consistency"] for r in results if r["script_consistency"] != ""]),
        "stt_ms_p50": percentile(stt_ms, 50),
        "stt_ms_p95": percentile(stt_ms, 95),
        "total_ms_p50": percentile(total_ms, 50),
        "total_ms_p95": percentile(total_ms, 95),
        "confusion": {f"{t}→{p}": n for (t, p), n in sorted(confusion.items())},
    }


def fmt(value, as_percent: bool = True) -> str:
    if value is None:
        return "–"
    if as_percent and isinstance(value, float):
        return f"{value * 100:.1f}%"
    return str(value)


def write_markdown(summaries: dict[str, dict], path: Path) -> None:
    models = list(summaries)
    metrics = [
        ("Clips", "clips"),
        ("Language accuracy (constrained + Hinglish)", "language_accuracy"),
        ("Language accuracy (raw Whisper, monolingual)", "unconstrained_accuracy"),
        ("Command routing accuracy", "routing_accuracy"),
        ("Fact preservation", "fact_preservation"),
        ("Self-correction accuracy", "self_correction_accuracy"),
        ("Clips where LLM dropped a fact (caught)", "llm_dropped_facts_clips"),
        ("Clips where LLM invented a number (caught)", "llm_invented_clips"),
        ("Clips with a number nobody said in the final text", "numbers_not_spoken_clips"),
        ("Clips where the LLM failed (should be 0)", "llm_failures"),
        ("Script consistency", "script_consistency"),
        ("STT latency p50 (ms)", "stt_ms_p50"),
        ("STT latency p95 (ms)", "stt_ms_p95"),
        ("End-to-end p50 (ms)", "total_ms_p50"),
        ("End-to-end p95 (ms)", "total_ms_p95"),
    ]
    lines = ["# Evaluation results", "", "| Metric | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for label, key in metrics:
        as_percent = not key.endswith("_ms_p50") and not key.endswith("_ms_p95") and key != "clips"
        lines.append(f"| {label} | " + " | ".join(fmt(summaries[m][key], as_percent) for m in models) + " |")

    for title, key in [("WER by language", "wer_by_language"), ("CER by language", "cer_by_language"),
                       ("Language accuracy by category", "accuracy_by_category")]:
        keys = sorted({k for m in models for k in summaries[m][key]})
        lines += ["", f"## {title}", "", "| | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for k in keys:
            lines.append(f"| {k} | " + " | ".join(fmt(summaries[m][key].get(k)) for m in models) + " |")

    lines += ["", "## Language confusion (true → predicted: count)", ""]
    for m in models:
        lines.append(f"**{m}:** " + ", ".join(f"{k}: {v}" for k, v in summaries[m]["confusion"].items()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    # Windows terminals (Git Bash especially) may default to cp1252, which can't print ✓ or Devanagari.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", default="tiny,small", help="comma-separated Whisper sizes")
    parser.add_argument("--dataset", default=str(ROOT / "eval" / "dataset.csv"))
    parser.add_argument("--clips", default=str(ROOT / "eval" / "clips"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "results"))
    parser.add_argument("--no-llm", action="store_true", help="skip Groq; polish uses the rule-based fallback")
    parser.add_argument("--use-hints", action="store_true", help="give the true language to Whisper (upper bound)")
    parser.add_argument("--no-marathi-model", action="store_true", help="use the general model for Marathi too")
    args = parser.parse_args()

    dataset = Path(args.dataset)
    if not dataset.exists():
        sys.exit(f"{dataset} not found. Record clips in the app's Dataset Recorder tab first.")
    with dataset.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    # Clips keep the labels they were recorded with; the Devanagari references were added to prompts.csv later.
    with (ROOT / "eval" / "prompts.csv").open(encoding="utf-8", newline="") as fh:
        devanagari = {p["id"]: p.get("spoken_devanagari", "") for p in csv.DictReader(fh)}
    for row in rows:
        row["spoken_devanagari"] = devanagari.get(row["id"], "")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        results = asyncio.run(evaluate_model(model, rows, Path(args.clips), not args.no_llm, args.use_hints,
                                             not args.no_marathi_model))
        if not results:
            continue
        with (out_dir / f"{model}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        summaries[model] = summarize(results)

    if not summaries:
        sys.exit("No clips were evaluated.")
    (out_dir / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    write_markdown(summaries, out_dir / "summary.md")
    print(f"\nWrote {out_dir / 'summary.md'}")
    print((out_dir / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
