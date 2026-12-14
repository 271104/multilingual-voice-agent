import base64
import csv

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import FakeLLM, FakeSTT, FakeTTS

AUDIO = {"audio": ("clip.webm", b"fake-audio-bytes", "audio/webm")}


def client_for(services) -> TestClient:
    return TestClient(create_app(services))


def test_health(make_services):
    with client_for(make_services()) as client:
        body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["llm"] is False


def test_dictation_polishes_hinglish_and_reports_timings(make_services):
    stt = FakeSTT("um kal meeting 4 baje hai", "en")
    services = make_services(stt=stt, llm=FakeLLM("Kal meeting 4 baje hai."))
    with client_for(services) as client:
        body = client.post("/api/dictate", files=AUDIO, data={"previous_text": "Hi team."}).json()
    assert body["language"] == "hinglish"
    assert body["is_command"] is False
    assert body["output_text"] == "Hi team. Kal meeting 4 baje hai."
    assert body["target_script"] == "latin" and body["script_consistency"] == 1.0
    assert {"stt", "polish", "total"} <= set(body["timings_ms"])


def test_spoken_command_edits_previous_text(make_services):
    services = make_services(stt=FakeSTT("isko formal bana do", "en"), llm=FakeLLM("Dear team, the meeting is tomorrow."))
    with client_for(services) as client:
        body = client.post("/api/dictate", files=AUDIO, data={"previous_text": "kal meeting hai"}).json()
    assert body["is_command"] is True and body["intent"] == "formal"
    assert body["output_text"] == "Dear team, the meeting is tomorrow."


def dictate_with_trailing_command(make_services, *llm_replies):
    stt = FakeSTT("कल मीटिंग पाच बजे है, इसको फोरमल बनादो.", "hi")
    services = make_services(stt=stt, llm=FakeLLM(*llm_replies))
    with client_for(services) as client:
        data = {"target_script": "latin", "previous_text": "Hi team."}
        return client.post("/api/dictate", files=AUDIO, data=data).json()


def test_command_spoken_in_the_same_clip(make_services):
    body = dictate_with_trailing_command(make_services, "Kal meeting 5 baje hai.", "Kal ki meeting 5 baje nirdharit hai.")
    assert body["output_text"] == "Hi team. Kal ki meeting 5 baje nirdharit hai."
    assert body["trailing_command"] == "formal" and body["is_command"] is False
    assert body["checked_facts"] == ["5"]


def test_trailing_edit_that_drops_a_fact_is_not_applied(make_services):
    body = dictate_with_trailing_command(make_services, "Kal meeting 5 baje hai.", "Kal meeting nirdharit hai.")
    assert body["output_text"] == "Hi team. Kal meeting 5 baje hai."
    assert "dropped 5" in body["llm_error"]


def test_trailing_edit_that_invents_a_number_is_not_applied(make_services):
    body = dictate_with_trailing_command(make_services, "Kal meeting 5 baje hai.", "Kal meeting 5 baje, room 12 mein hai.")
    assert body["output_text"] == "Hi team. Kal meeting 5 baje hai."
    assert "made up 12" in body["llm_error"]


def test_hinglish_hint_is_decoded_as_hindi(make_services):
    stt = FakeSTT("कल meeting है", "hi")
    with client_for(make_services(stt=stt)) as client:
        body = client.post("/api/dictate", files=AUDIO, data={"language_hint": "hinglish"}).json()
    assert stt.calls == ["hi"]  # never "en": that would make Whisper translate
    assert body["language"] == "hinglish"


def test_agent_returns_spoken_answer(make_services):
    tts = FakeTTS()
    services = make_services(stt=FakeSTT("मुंबई कहाँ है?", "hi"), llm=FakeLLM("मुंबई महाराष्ट्र में है।"), tts=tts)
    with client_for(services) as client:
        body = client.post("/api/agent", files=AUDIO).json()
    assert body["answer"] == "मुंबई महाराष्ट्र में है।" and body["source"] == "llm"
    assert base64.b64decode(body["audio_b64"]) == b"ID3-fake-mp3"
    assert tts.calls == [("मुंबई महाराष्ट्र में है।", "hi")]
    assert {"stt", "llm", "tts"} <= set(body["timings_ms"])


def test_validation_errors(make_services):
    with client_for(make_services()) as client:
        assert client.post("/api/dictate", files={"audio": ("a.webm", b"", "audio/webm")}).status_code == 400
        assert client.post("/api/dictate", files=AUDIO, data={"tone": "angry"}).status_code == 422


def test_dataset_recorder_saves_and_replaces_clips(make_services, tmp_path):
    (tmp_path / "prompts.csv").write_text(
        "id,category,language,spoken_text,ideal_output,target_script,must_keep,must_drop,is_command\n"
        "hg01,hinglish,hinglish,kal meeting hai,Kal meeting hai.,latin,,,0\n",
        encoding="utf-8",
    )
    with client_for(make_services()) as client:
        assert client.get("/api/prompts").json()[0]["id"] == "hg01"
        for _ in range(2):  # recording twice must replace, not duplicate
            saved = client.post("/api/dataset/clip", files=AUDIO, data={"prompt_id": "hg01", "speaker": "Shubham K"}).json()
    assert saved == {"saved": "hg01__shubham_k.webm"}
    rows = list(csv.DictReader((tmp_path / "dataset.csv").open(encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["language"] == "hinglish"
    assert (tmp_path / "clips" / "hg01__shubham_k.webm").read_bytes() == b"fake-audio-bytes"


def test_recorder_reports_progress_per_speaker(make_services, tmp_path):
    (tmp_path / "prompts.csv").write_text("id,category,language,spoken_text\nen01,english,en,Hello\n", encoding="utf-8")
    with client_for(make_services()) as client:
        assert client.get("/api/dataset/recorded", params={"speaker": "Shubham"}).json() == []
        client.post("/api/dataset/clip", files=AUDIO, data={"prompt_id": "en01", "speaker": "Shubham"})
        assert client.get("/api/dataset/recorded", params={"speaker": "shubham "}).json() == ["en01"]
        assert client.get("/api/dataset/recorded", params={"speaker": "Riya"}).json() == []
