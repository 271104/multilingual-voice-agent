import asyncio

from app.polish import build_polish_prompt, light_clean, polish_transcript
from tests.conftest import FakeLLM

RAW = "um mujhe Friday tak 4500 rupees transfer karne hain"


def run(llm):
    return asyncio.run(polish_transcript(RAW, "hinglish", "latin", "neutral", llm))


def test_good_llm_output_is_used():
    result = run(FakeLLM("Mujhe Friday tak ₹4,500 transfer karne hain."))
    assert result.strategy == "llm"
    assert result.text == "Mujhe Friday tak ₹4,500 transfer karne hain."


def test_dropped_fact_triggers_strict_retry():
    llm = FakeLLM("Mujhe jaldi paise transfer karne hain.", "Mujhe Friday tak ₹4,500 transfer karne hain.")
    result = run(llm)
    assert result.strategy == "llm_strict"
    assert result.missing_entities == ["4500", "friday"]
    assert "MUST contain" in llm.calls[1][0]  # the retry prompt lists the facts to keep


def test_falls_back_to_rule_based_clean_up_when_llm_keeps_dropping_facts():
    result = run(FakeLLM("Paise bhej do.", "Paise jaldi bhej do."))
    assert result.strategy == "fallback_light"
    assert result.text == "Mujhe Friday tak 4500 rupees transfer karne hain."


def test_llm_failure_and_missing_llm_degrade_gracefully():
    assert run(FakeLLM(fail=True)).strategy == "fallback_light"
    assert run(None).strategy == "no_llm"


def test_prompt_example_is_written_in_the_target_script():
    assert "becomes 'Teen kilo aloo lana.'" in build_polish_prompt("hi", "latin", "neutral", [])
    assert "becomes 'तीन किलो आलू लाना।'" in build_polish_prompt("hi", "devanagari", "neutral", [])
    assert "becomes" not in build_polish_prompt("ta", "tamil", "neutral", [])


def polish_hindi(llm):
    raw = "कल मीटिंग 4 बजे है, नहीं नहीं 5 बजे"
    return asyncio.run(polish_transcript(raw, "hi", "latin", "neutral", llm))


def polish_time_pe(llm):
    return asyncio.run(polish_transcript("सब लोग ताईन पे आजाना", "hi", "latin", "neutral", llm))


def test_invented_number_triggers_strict_retry():
    llm = FakeLLM("Sab log 10 pe aa jana.", "Sab log time pe aa jana.")
    result = polish_time_pe(llm)
    assert result.strategy == "llm_strict" and result.text == "Sab log time pe aa jana."
    assert result.invented_numbers == ["10"] and "wrote 10" in llm.calls[1][0]
    assert "misheard or misspelt" in llm.calls[0][0] and "misheard or misspelt" not in llm.calls[1][0]


def test_repeated_invention_falls_back_to_what_was_heard():
    llm = FakeLLM("Sab log 10 pe aa jana.", "Sab log 10 baje aa jana.", "Sab log tain pe aajana.")
    result = polish_time_pe(llm)
    assert result.strategy == "fallback_light"
    assert result.text == "Sab log tain pe aajana."  # the raw transcript, converted to Roman but not "repaired"


def test_wrong_script_is_converted():
    llm = FakeLLM("कल मीटिंग 5 बजे है।", "Kal meeting 5 baje hai.")
    assert polish_hindi(llm).text == "Kal meeting 5 baje hai."
    assert llm.calls[1][1] == "कल मीटिंग 5 बजे है।"  # converts the polished text, not the raw transcript


def test_script_conversion_that_loses_a_fact_is_rejected():
    llm = FakeLLM("कल मीटिंग 5 बजे है।", "Kal shaam ko meeting hai.")
    assert polish_hindi(llm).text == "कल मीटिंग 5 बजे है।"


def test_correct_script_needs_no_extra_call():
    llm = FakeLLM("Kal meeting 5 baje hai.")
    polish_hindi(llm)
    assert len(llm.calls) == 1


def test_light_clean():
    assert light_clean("um so, uh, the report is ready") == "So, the report is ready."
