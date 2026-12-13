import json
import threading
from pathlib import Path

import httpx
import pytest

from copilot import prepare
from copilot.claude_llm import LLMError
from copilot.config import Settings
from copilot.gemini_llm import GeminiLLM
from copilot.llm import make_llm, prep_model
from copilot.prompt import MODES
from copilot.prompt import Turn
from test_pipeline import FakeLLM, run_engine


def gemini_with(handler) -> GeminiLLM:
    llm = GeminiLLM("AIza-test-key", "gemini-test", "minimal", 500)
    llm._client = httpx.Client(base_url="https://x/v1beta", transport=httpx.MockTransport(handler))
    return llm


def sse(*chunks) -> bytes:
    return "".join(f"data: {json.dumps(c)}\r\n\r\n" for c in chunks).encode()


def test_gemini_streams_answer_and_skips_thoughts():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"], seen["body"] = str(req.url), json.loads(req.content)
        return httpx.Response(200, content=sse(
            {"candidates": [{"content": {"parts": [{"text": "plan...", "thought": True}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "Hi Mr. Osama, "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "quick one."}]}, "finishReason": "STOP"}],
             "usageMetadata": {"cachedContentTokenCount": 2048}, "modelVersion": "gemini-test-001"},
        ))

    llm = gemini_with(handler)
    out = "".join(llm.stream("RULES", "Conversation", threading.Event()))
    assert out == "Hi Mr. Osama, quick one."
    assert ":streamGenerateContent" in seen["url"] and "alt=sse" in seen["url"]
    body = seen["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "RULES"
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}
    assert llm.last_cache_read == 2048 and llm.last_model == "gemini-test-001"


def test_gemini_errors_are_clear():
    llm = gemini_with(lambda req: httpx.Response(400, json={"error": {"message": "API key not valid."}}))
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        list(llm.stream("s", "u", threading.Event()))
    llm = gemini_with(lambda req: httpx.Response(429, json={"error": {"message": "quota"}}))
    with pytest.raises(LLMError, match="limit"):
        llm.generate("s", "u")


def test_endpoint_from_key_shape():
    assert GeminiLLM("AIzaSyX", "m", "", 10).endpoint == "studio"
    assert GeminiLLM("AQ.Ab8X", "m", "", 10).endpoint == "vertex"
    assert GeminiLLM("AQ.Ab8X", "m", "", 10, endpoint="studio").endpoint == "studio"


def test_provider_choice(monkeypatch):
    base = Settings("g", "a", "stt", "claude-x", "low", None, 600, 3, True, 100)
    from dataclasses import replace
    gem = replace(base, provider="gemini", gemini_api_key="k")
    assert type(make_llm(gem)).__name__ == "GeminiLLM"
    assert gem.llm_key == ("GEMINI_API_KEY", "k")
    assert prep_model(gem) == "gemini-3.8-flash"
    assert type(make_llm(base)).__name__ == "ClaudeLLM"


def test_suggest_with_nothing_said_gives_an_opening_line():
    llm = FakeLLM(tokens=("Hi Mr. Osama.",))
    res, _ = run_engine(llm, lambda e: e.suggest())
    assert res and res[0][1] == "Hi Mr. Osama."
    assert "nobody has spoken yet" in llm.calls[0][1]


def test_prepare_skips_secrets(tmp_path: Path):
    (tmp_path / ".env").write_text("GROQ_API_KEY=gsk_abcdefghijklmnopqrstuv")
    (tmp_path / "notes.md").write_text("Use key sk-ant-abcdefghijklmnopqrstuvwxyz here.\npassword: hunter2\nok")
    (tmp_path / "image.png").write_bytes(b"\x89PNG\x00\x00")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "x.js").write_text("junk")
    paths = prepare.folder_files(tmp_path)
    assert [p.name for p in paths] == ["notes.md"]
    files, skipped = prepare.collect(paths, tmp_path)
    text = files[0][1]
    assert "sk-ant" not in text and "hunter2" not in text and "ok" in text
    msg = prepare.message("Osama", "the captcha", files)
    assert "===== file: notes.md =====" in msg
    assert "Opening line" in prepare.system(MODES["team"])


def test_a_question_always_gets_an_answer():
    from copilot.prompt import NO_REPLY, Turn, build_user_message, system_prompt
    asked = build_user_message([Turn("them", "What's on your mind?")], other="Teammate")
    assert "asked me a question" in asked
    assert "asked me a question" not in build_user_message([Turn("them", "Okay, one sec.")])
    rules = system_prompt("p", "b", "team")
    assert rules.count(f"exactly {NO_REPLY}") == 1  # one rule for staying quiet, not one per call type


def test_dash_then_answer_keeps_the_answer():
    llm = FakeLLM(tokens=("—\n", "Thanks, next topic."))
    res, _ = run_engine(llm, lambda e: e.add_turn(Turn("them", "Good, let us move to the budget part now.")))
    assert res[0][1] == "Thanks, next topic." and not res[0][2]["no_reply"]


def test_prompt_asks_to_push_back_not_just_agree():
    from copilot.prompt import system_prompt
    for mk in ("client", "team", "english", "present"):
        text = system_prompt("me", "notes", mk)
        assert "don't just agree" in text
        assert "Don't agree by default" in text
