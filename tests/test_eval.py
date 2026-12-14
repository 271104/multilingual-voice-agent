import asyncio

import pytest

from app.llm import LLMError
from eval import run_eval
from eval.run_eval import PatientLLM, contains_item, error_rates, normalize_for_wer, pick_reference, summarize


def test_normalize_keeps_matras_and_drops_punctuation():
    assert normalize_for_wer("मुझे कल तक रिपोर्ट भेज दो।") == "मुझे कल तक रिपोर्ट भेज दो"
    assert normalize_for_wer("Pay ₹12,500!") == "pay 12500"


def test_error_rates_skip_script_mismatch():
    assert error_rates("kal meeting hai", "कल मीटिंग है") == (None, None, True)
    wer, cer, mismatch = error_rates("send the report today", "send report today")
    assert wer == pytest.approx(0.25) and not mismatch


def test_contains_item_is_exact_for_numbers():
    assert contains_item("Let's meet at 5 pm.", "5")
    assert not contains_item("Let's meet at 5 pm.", "4")
    assert not contains_item("Budget is 45", "4")


def test_contains_item_accepts_spoken_numbers():
    assert contains_item("Kal meeting paanch baje hai.", "5")
    assert contains_item("मीटिंग चार बजे है", "4")


def test_hinglish_reference_follows_the_transcript_script():
    row = {"spoken_text": "kal meeting hai", "spoken_devanagari": "कल मीटिंग है"}
    assert pick_reference(row, "कल मिटिंग है") == "कल मीटिंग है"
    assert pick_reference(row, "kal meeting hai") == "kal meeting hai"
    assert pick_reference({"spoken_text": "मला जायचं आहे"}, "मला") == "मला जायचं आहे"


class RateLimitedLLM:
    def __init__(self, retry_after_s, message="429"):
        self.retry_after_s, self.message, self.calls = retry_after_s, message, 0

    async def complete(self, system, user, temperature=0.2, max_tokens=512):
        self.calls += 1
        if self.calls == 1:
            raise LLMError(self.message, self.retry_after_s)
        return "ok"


def test_rate_limit_is_waited_out_and_not_counted_as_latency(monkeypatch):
    async def no_sleep(seconds):
        pass

    monkeypatch.setattr(run_eval.asyncio, "sleep", no_sleep)
    llm = PatientLLM(RateLimitedLLM(3))
    assert asyncio.run(llm.complete("s", "u")) == "ok" and llm.waited_ms > 0
    with pytest.raises(LLMError):  # the daily limit: give up instead of hanging
        asyncio.run(PatientLLM(RateLimitedLLM(3600)).complete("s", "u"))


def test_daily_limit_stops_the_run():
    with pytest.raises(SystemExit, match="daily token limit"):
        asyncio.run(PatientLLM(RateLimitedLLM(5, "429: tokens per day (TPD)")).complete("s", "u"))


def test_summary_rates():
    rows = [
        {"category": "hindi", "true_language": "hi", "predicted_language": "hi", "language_correct": True,
         "unconstrained_correct": True, "wer": 0.1, "cer": 0.05, "script_mismatch": False, "routing_correct": True,
         "facts_kept": "", "self_correction_ok": "", "llm_dropped": "", "script_consistency": 1.0,
         "stt_ms": 800.0, "total_ms": 1200.0},
        {"category": "marathi", "true_language": "mr", "predicted_language": "hi", "language_correct": False,
         "unconstrained_correct": False, "wer": "", "cer": "", "script_mismatch": False, "routing_correct": True,
         "facts_kept": True, "self_correction_ok": "", "llm_dropped": "4500", "script_consistency": 0.5,
         "stt_ms": 900.0, "total_ms": 1500.0},
    ]
    s = summarize(rows)
    assert s["language_accuracy"] == 0.5
    assert s["fact_preservation"] == 1.0 and s["self_correction_accuracy"] is None
    assert s["confusion"] == {"hi→hi": 1, "mr→hi": 1}
    assert s["llm_dropped_facts_clips"] == 1
