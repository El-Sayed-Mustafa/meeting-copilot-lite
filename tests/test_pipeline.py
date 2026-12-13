import threading
import time

import numpy as np

from copilot.audio import to_16k_mono
from copilot.config import Settings
from copilot.engine import Callbacks, Engine
from copilot.claude_llm import ClaudeLLM, LLMError
from copilot.groq_client import clean_transcript
from copilot.prompt import NO_REPLY, Turn, build_user_message, should_trigger, system_prompt
from copilot.vad import FRAME_SAMPLES, SAMPLE_RATE, Segmenter


def tone(seconds, amp=8000, freq=220):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    # Harmonics so webrtcvad treats it as voice-like.
    x = sum(np.sin(2 * np.pi * freq * k * t) / k for k in range(1, 8))
    return (amp * x / 2).astype(np.int16).tobytes()


def silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.int16).tobytes()


def test_segmenter_emits_one_utterance_after_pause():
    got = []
    seg = Segmenter("them", got.append, end_silence_ms=600)
    seg.feed(silence(0.5) + tone(1.5) + silence(1.0))
    assert len(got) == 1
    assert 1.2 < got[0].seconds < 2.2
    assert got[0].source == "them"


def test_segmenter_ignores_silence_and_short_blips():
    got = []
    seg = Segmenter("me", got.append)
    seg.feed(silence(2.0) + tone(0.15) + silence(1.0))
    assert got == []


def test_segmenter_force_cuts_monologue():
    got = []
    seg = Segmenter("them", got.append, max_seconds=3.0)
    seg.feed(tone(7.0))
    assert len(got) >= 2


def test_segmenter_handles_odd_chunk_sizes():
    got = []
    seg = Segmenter("them", got.append)
    data = tone(1.0) + silence(1.0)
    for i in range(0, len(data), FRAME_SAMPLES * 2 - 6):
        seg.feed(data[i:i + FRAME_SAMPLES * 2 - 6])
    assert len(got) == 1


def test_resample_48k_stereo_to_16k_mono():
    stereo = np.zeros((4800, 2), dtype=np.int16).tobytes()
    out = to_16k_mono(stereo, channels=2, rate=48000)
    assert len(out) == 1600 * 2
    out = to_16k_mono(np.zeros(4410, dtype=np.int16).tobytes(), channels=1, rate=44100)
    assert abs(len(out) // 2 - 1600) <= 1


def test_whisper_hallucinations_dropped():
    assert clean_transcript(" Thank you. ") == ""
    assert clean_transcript("Thanks for watching!") == ""
    assert clean_transcript("Can you  share the timeline?") == "Can you share the timeline?"


def test_prompt_contains_context_and_labels():
    sysmsg = system_prompt("PROFILE-X", "BRIEF-Y")
    assert "PROFILE-X" in sysmsg and "BRIEF-Y" in sysmsg
    user = build_user_message([Turn("them", "How much?"), Turn("me", "It depends on scope")])
    assert "Client: How much?" in user and "Me: It depends on scope" in user


def test_my_backchannel_does_not_split_two_client_questions():
    user = build_user_message([Turn("them", "What's your timeline?"), Turn("me", "Mm-hmm."),
                               Turn("them", "And do you know Power BI?")])
    assert "Client: What's your timeline? And do you know Power BI?" in user
    assert "Me:" not in user


def test_rules_ask_for_one_sentence_per_line_and_all_questions():
    from copilot.prompt import RULES, TOPIC_MARK
    assert "own line" in RULES and "everything the client asked" in RULES and TOPIC_MARK in RULES


def test_consecutive_pieces_from_same_speaker_are_merged():
    user = build_user_message([Turn("them", "Thanks for joining."), Turn("them", "How long would it take?"),
                               Turn("me", "Good question.")])
    assert "Client: Thanks for joining. How long would it take?" in user
    assert user.count("Client:") == 1


def test_trigger_only_on_client_with_enough_words():
    assert should_trigger(Turn("them", "what is your timeline"), 3)
    assert not should_trigger(Turn("them", "ok"), 3)
    assert not should_trigger(Turn("me", "what is your timeline"), 3)


# ---- engine with fake STT / LLM ------------------------------------------

class FakeSTT:
    def transcribe(self, pcm, model, language):
        return "Can you build the dashboard this week?"

    def warm_up(self):
        pass

    def close(self):
        pass


class FakeLLM:
    def __init__(self, tokens=("Sure, ", "I can ", "do that."), error=None, delay=0.0):
        self.tokens, self.error, self.delay = tokens, error, delay
        self.last_model = "claude-test"
        self.calls = []

    def stream(self, system, user, cancelled):
        self.calls.append((system, user))
        if self.error:
            raise self.error
        for t in self.tokens:
            time.sleep(self.delay)
            if cancelled.is_set():
                return
            yield t

    def translate(self, text, system, model=None):
        return "ترجمة: " + text

    def warm_up(self):
        pass

    def close(self):
        pass


def settings():
    return Settings("g", "a", "stt", "claude-test", "low", None, 600, 3, True, 100)


def run_engine(llm, action, expect="done"):
    fired = threading.Event()
    results, errors = [], []
    cb = Callbacks(
        on_suggestion_done=lambda g, text, m: (results.append((g, text, m)), fired.set()),
        on_error=lambda e: (errors.append(e), fired.set()),
    )
    eng = Engine(settings(), "SYS", cb, stt=FakeSTT(), llm=llm)
    action(eng)
    assert fired.wait(3), "engine produced nothing"
    time.sleep(0.2)
    eng.shutdown()
    return results, errors


def test_client_turn_produces_streamed_suggestion():
    llm = FakeLLM()
    res, _ = run_engine(llm, lambda e: e.add_turn(Turn("them", "Can you start on Monday?")))
    assert res[0][1] == "Sure, I can do that."
    assert res[0][2]["model"] == "claude-test"
    system, user = llm.calls[0]
    assert system == "SYS" and "Client: Can you start on Monday?" in user


def test_llm_error_reaches_the_window():
    res, errors = run_engine(FakeLLM(error=LLMError("Claude rate limit reached.")),
                             lambda e: e.add_turn(Turn("them", "What would this cost us?")))
    assert res == [] and "rate limit" in errors[0]


def test_new_client_turn_cancels_old_suggestion():
    llm = FakeLLM(tokens=tuple("abcdefghij"), delay=0.05)

    def two_turns(e):
        e.add_turn(Turn("them", "First question about scope here"))
        time.sleep(0.1)
        e.add_turn(Turn("them", "Actually, what about the price"))

    res, _ = run_engine(llm, two_turns)
    assert len(res) == 1 and res[0][0] == 2


def test_no_reply_marker_flagged():
    res, _ = run_engine(FakeLLM(tokens=(NO_REPLY,)), lambda e: e.add_turn(Turn("them", "Sorry, I was talking to my colleague there.")))
    assert res[0][2]["no_reply"] is True


# ---- ClaudeLLM request shape and refusal handling (SDK stubbed) -----------

class _Final:
    def __init__(self, stop_reason):
        self.stop_reason, self.model = stop_reason, "claude-opus-5-5"


class _Stream:
    def __init__(self, stop_reason):
        self.text_stream = iter(["Hi ", "there"])
        self._final = _Final(stop_reason)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self._final


def stub_llm(stop_reason="end_turn"):
    llm = ClaudeLLM("sk-test", "claude-opus-5-5", "low", 4000)
    sent = {}

    def fake_stream(**kwargs):
        sent.update(kwargs)
        return _Stream(stop_reason)

    llm.client.beta.messages.stream = fake_stream
    return llm, sent


def test_claude_request_caches_system_and_sets_effort():
    llm, sent = stub_llm()
    out = "".join(llm.stream("SYSTEM", "USER", threading.Event()))
    assert out == "Hi there"
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert sent["output_config"] == {"effort": "low"}
    assert sent["fallbacks"] == "default" and "temperature" not in sent


def test_claude_refusal_becomes_error():
    llm, _ = stub_llm("refusal")
    try:
        list(llm.stream("S", "U", threading.Event()))
    except LLMError as e:
        assert "declined" in str(e)
    else:
        raise AssertionError("refusal not reported")


# ---- Groq -> local Whisper fallback ---------------------------------------

import httpx
from copilot.groq_client import GroqError
from copilot.stt_router import FallbackSTT


def test_groq_stays_on_key_until_limited(monkeypatch):
    from copilot.groq_client import GroqClient

    quota = []
    client = GroqClient("one, two, ,three,one", quota.append)
    used = []
    statuses = iter([200, 429, 200, 200, 429, 200, 429])

    def post(path, *, headers, **kwargs):
        used.append(headers["Authorization"])
        status = next(statuses)
        limits = {"x-ratelimit-remaining-requests": "19", "x-ratelimit-limit-requests": "20"}
        return httpx.Response(status, headers=limits if status == 200 else {"retry-after": "30"},
                              json={"text": "Hello"})

    monkeypatch.setattr(client._http, "post", post)
    try:
        for _ in range(4):
            assert client.transcribe(b"", "model", None) == "Hello"
        import pytest
        with pytest.raises(GroqError) as caught:
            client.transcribe(b"", "model", None)
        assert caught.value.status == 429 and 0 < caught.value.retry_after <= 30
    finally:
        client.close()
    assert used == ["Bearer one", "Bearer one", "Bearer two", "Bearer two",
                    "Bearer two", "Bearer three", "Bearer three"]
    assert "19/20 daily requests remaining" in quota[0]
    assert "key 2" in quota[2]
    assert "unavailable" in quota[-1] and "rate limit reached" in quota[-1]


class ScriptedSTT:
    def __init__(self, name, errors=()):
        self.name, self.errors, self.calls = name, list(errors), 0

    def transcribe(self, pcm, model, language):
        self.calls += 1
        if self.errors:
            err = self.errors.pop(0)
            if err:
                raise err
        return self.name


def limit(retry_after=None):
    e = GroqError(429, "limit")
    e.retry_after = retry_after
    return e


def router(primary_errors=()):
    now = [0.0]
    msgs = []
    groq, local = ScriptedSTT("groq", primary_errors), ScriptedSTT("local")
    r = FallbackSTT(groq, local, on_switch=msgs.append, clock=lambda: now[0])
    return r, groq, local, now, msgs


def test_rate_limit_switches_to_local_for_retry_after():
    r, groq, local, now, msgs = router([limit(30)])
    assert r.transcribe(b"", "m", None) == "local"          # the failed piece is not lost
    assert r.active == "local" and "limit" in msgs[0]
    now[0] = 10
    assert r.transcribe(b"", "m", None) == "local" and groq.calls == 1  # Groq left alone while cooling down
    now[0] = 31
    assert r.transcribe(b"", "m", None) == "groq"
    assert msgs[-1] == "Back on Groq"


def test_offline_switches_to_local():
    r, *_ = router([httpx.ConnectError("no internet")])
    assert r.transcribe(b"", "m", None) == "local"


def test_other_groq_errors_are_not_hidden():
    r, *_ = router([GroqError(401, "bad key")])
    try:
        r.transcribe(b"", "m", None)
    except GroqError as e:
        assert e.status == 401
    else:
        raise AssertionError("401 swallowed")


def test_without_backup_rate_limit_is_reported():
    groq = ScriptedSTT("groq", [limit()])
    try:
        FallbackSTT(groq, None).transcribe(b"", "m", None)
    except GroqError as e:
        assert e.status == 429
    else:
        raise AssertionError("429 swallowed")


def test_client_turn_is_translated_beside_the_suggestion():
    got = threading.Event()
    seen = []
    cb = Callbacks(on_translation=lambda turn, ar: (seen.append((turn.text, ar)), got.set()))
    eng = Engine(settings(), "SYS", cb, stt=FakeSTT(), llm=FakeLLM())
    eng.translate_enabled = True  # off by default; the engine still supports it
    eng.add_turn(Turn("me", "I can share my screen now"))
    eng.add_turn(Turn("them", "What is your timeline?"))
    assert got.wait(3)
    eng.shutdown()
    assert seen == [("What is your timeline?", "ترجمة: What is your timeline?")]  # only the client is translated


def test_context_store_profiles_clients_and_selection(tmp_path):
    from copilot.contexts import NO_CLIENT, ContextStore
    (tmp_path / "profile.md").write_text("Name: Akram Taha\nSkills: SQL", encoding="utf-8")
    store = ContextStore(tmp_path)
    assert store.names("profile") == ["Akram Taha"]          # old single file migrated
    store.write("profile", "Elsayed", "Name: Elsayed")
    store.write("client", "Acme: dashboards?", "Needs Power BI")  # unsafe chars stripped
    assert store.names("client") == ["Acme dashboards"]
    assert store.selected()["client"] == NO_CLIENT
    store.select("profile", "Elsayed")
    store.select("client", "Acme dashboards")
    assert store.current_texts() == ("Name: Elsayed", "Needs Power BI")


def test_suggestion_is_shown_one_sentence_per_line_with_topics():
    from copilot.ui import format_suggestion
    out = format_suggestion("» Timeline\nIt depends on the data. Can you share a sample? 2 weeks is typical.\n"
                            "» Power BI\nYes, I use it daily.")
    assert out.count("<p") == 6                       # 2 topic headings + 4 sentences
    assert "Timeline</p>" in out and "Can you share a sample?</p>" in out
    assert format_suggestion("Use e.g. SQL here.") .count("<p") == 1   # "e.g. SQL" isn't split


# ---- following the speaker device Meet actually plays on ------------------

from copilot.audio import LoopbackFollower


def test_follower_switches_to_the_device_that_is_playing():
    f = LoopbackFollower("Headphones (Stereo)")
    quiet, loud = silence(0.02), tone(0.02)
    assert f.accept("Headphones (Stereo)", quiet, 0.0) == (True, False)
    assert f.accept("Headset (Hands-Free)", loud, 0.5) == (True, True)    # Meet plays here
    assert f.active == "Headset (Hands-Free)"
    assert f.accept("Headphones (Stereo)", quiet, 0.52) == (False, False)  # old default ignored now


def test_follower_does_not_jump_while_current_device_is_talking():
    f = LoopbackFollower("A")
    loud = tone(0.02)
    f.accept("A", loud, 0.0)
    assert f.accept("B", loud, 0.1) == (False, False)   # A spoke 0.1 s ago: stay on A
    assert f.accept("B", loud, 0.6) == (True, True)     # A quiet for 0.6 s: follow B


# ---- call types, per-type briefs, speed --------------------------------------

def test_each_call_type_has_its_own_rules_and_labels():
    from copilot.prompt import FIX_MARK, MODES
    team = system_prompt("P", "NOTES", "team")
    assert "teammate" in team and "not a client" in team and "## Project notes\nNOTES" in team
    english = system_prompt("P", "TOPIC", "english")
    assert FIX_MARK in english and "always in English" in english
    assert "freelancer" in system_prompt("P", "B")  # client call stays the default
    user = build_user_message([Turn("them", "Did the refill run?")], other=MODES["team"].other)
    assert "Teammate: Did the refill run?" in user and "Client" not in user


def test_brief_is_remembered_per_call_type(tmp_path):
    from copilot.contexts import NO_CLIENT, ContextStore
    store = ContextStore(tmp_path)
    store.write("profile", "Elsayed", "Name: Elsayed")
    store.write("client", "Acme", "Client brief")
    store.write("client", "Scraper", "Project notes")
    store.select("client", "Acme")
    store.select("mode", "team")
    assert store.selected()["client"] == NO_CLIENT
    store.select("client", "Scraper")
    assert store.current_texts()[1] == "Project notes"
    store.select("mode", "client")
    assert store.selected() == {"mode": "client", "profile": "Elsayed", "client": "Acme"}


def test_arabic_speech_is_not_translated():
    from copilot.prompt import is_mostly_arabic
    assert is_mostly_arabic("هو الريفيل اشتغل الصبح ولا لا؟ check the queue")
    assert not is_mostly_arabic("Did the refill run this morning?")
    translated = []
    cb = Callbacks(on_translation=lambda t, a: translated.append(a))
    eng = Engine(settings(), "SYS", cb, stt=FakeSTT(), llm=FakeLLM())
    eng.translate_enabled = True
    eng.add_turn(Turn("them", "هو الريفيل اشتغل الصبح ولا لا؟"))
    eng.add_turn(Turn("them", "And how many accounts are limited?"))
    time.sleep(0.3)
    eng.shutdown()
    assert translated == ["ترجمة: And how many accounts are limited?"]


def test_engine_uses_the_call_type_label_and_prewarms_on_change():
    llm = FakeLLM()
    warmed = []
    llm.prewarm = warmed.append
    res, _ = run_engine(llm, lambda e: (e.set_context("TEAM-SYS", "team"),
                                        e.add_turn(Turn("them", "Is machine two still on old code?"))))
    system, user = llm.calls[0]
    assert system == "TEAM-SYS" and "Teammate: Is machine two" in user
    assert warmed == []  # not running: nothing to warm yet



def test_fast_mode_rate_limit_falls_back_to_standard(monkeypatch):
    import anthropic
    llm = ClaudeLLM("sk-test", "claude-opus-5-5", "low", 4000, speed="fast")
    sent = []

    class Limited(anthropic.RateLimitError):
        def __init__(self):
            self.status_code, self.message = 429, "fast mode rate limited"

    def fake_stream(**kwargs):
        sent.append(kwargs.get("speed"))
        if kwargs.get("speed") == "fast":
            raise Limited()
        return _Stream("end_turn")

    llm.client.beta.messages.stream = fake_stream
    assert "".join(llm.stream("S", "U", threading.Event())) == "Hi there"
    assert sent == ["fast", None]
    "".join(llm.stream("S", "U", threading.Event()))
    assert sent[-1] is None  # fast mode rests for a minute after its limit


def test_english_correction_line_is_shown_as_a_note():
    from copilot.ui import format_suggestion
    out = format_suggestion("✎ I went there yesterday.\nIt was really fun.")
    assert "Better: I went there yesterday." in out and out.count("<p") == 2


def test_say_this_card_keeps_replies_readable(tmp_path):
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from copilot.contexts import ContextStore
    from copilot.ui import Window
    app = QApplication.instance() or QApplication([])
    win = Window(lambda cb: Engine(settings(), "SYS", cb, stt=FakeSTT(), llm=FakeLLM()), ContextStore(tmp_path))
    shown = lambda: win.suggestion.toPlainText()
    done = {"speech_end_to_first_token_ms": 1, "stt_ms": 1, "llm_first_token_ms": 1}

    win._on_started(1); win._on_token(1, "First answer."); win._on_done(1, "First answer.", done)
    win._on_started(2)
    assert "First answer." in shown()                 # a new reply doesn't wipe the card early
    win._on_token(2, NO_REPLY); win._on_done(2, NO_REPLY, {**done, "no_reply": True})
    assert "First answer." in shown() and NO_REPLY not in shown()   # "no reply" leaves it alone

    win.hold_btn.setChecked(True)
    win._on_started(3); win._on_token(3, "Second answer."); win._on_done(3, "Second answer.", done)
    assert "Second answer." not in shown() and "waiting" in win.pill.text()   # frozen while held
    win.hold_btn.setChecked(False)
    text = shown()
    assert text.index("Second answer.") < text.index("EARLIER") < text.index("First answer.")
    win.engine.shutdown()
    win.close()


def test_no_arabic_translation_by_default(monkeypatch):
    from copilot.config import load_settings
    monkeypatch.delenv("TRANSLATE", raising=False)
    monkeypatch.setattr("copilot.config.load_dotenv", lambda *a, **k: None)
    assert load_settings().translate is False


def test_topics_newest_first_and_presentation_mode():
    from copilot.prompt import MODES
    sysmsg = system_prompt("P", "NOTES", "present")
    assert "newest first" in sysmsg and "## Presentation notes\nNOTES" in sysmsg
    assert "evaluat" in MODES["present"].who
    assert "newest topic first" in build_user_message([Turn("them", "Why Supabase?")], other="Evaluator")


# ---- cost: filler and STT junk never cost a request; Sonnet runs without thinking --

def test_filler_and_junk_do_not_trigger():
    from copilot.prompt import is_filler, is_stt_junk
    for text in ("Um...", "Okay, thank you so much.", "Next one, please.", "Yes, I see."):
        assert is_filler(text) and not should_trigger(Turn("them", text), 3)
    assert is_stt_junk("Единственное.")
    for text in ("How do you deal with money?", "Okay so what about the proxy?",
                 "البروكسي وقف النهاردة"):
        assert should_trigger(Turn("them", text), 3), text


def test_sonnet_request_has_no_thinking_and_no_fast_mode():
    from copilot.claude_llm import ClaudeLLM
    sonnet = ClaudeLLM("k", "claude-sonnet-5-5", "low", 100, speed="fast")._request("S", "U")
    assert sonnet["thinking"] == {"type": "between_tools"} and "speed" not in sonnet
    opus = ClaudeLLM("k", "claude-opus-5-5", "low", 100, speed="fast")._request("S", "U")
    assert opus["speed"] == "fast" and "thinking" not in opus


def test_history_is_trimmed():
    turns = [Turn("them" if i % 2 else "me", f"line number {i} here") for i in range(30)]
    assert build_user_message(turns).count("line number") == 8
