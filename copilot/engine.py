"""Pipeline: audio -> utterance -> transcript -> (client turn) -> streamed suggestion.

UI-agnostic: the window passes in callbacks. All callbacks fire on worker threads.
"""
from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

from .audio import Capture
from .claude_llm import LLMError
from .llm import label, make_llm
from .config import Settings
from .groq_client import GroqClient, GroqError
from .local_stt import LocalWhisper
from .stt_router import FallbackSTT
from .prompt import (DEFAULT_MODE, NO_REPLY, TOPIC_MARK, TRANSLATE_SYSTEM, Turn, build_opening_message,
                     build_user_message,
                     is_mostly_arabic, mode, should_trigger)
from .vad import Segmenter, Utterance

log = logging.getLogger(__name__)


@dataclass
class Callbacks:
    on_turn: Callable[[Turn], None] = lambda t: None
    on_translation: Callable[[Turn, str], None] = lambda turn, arabic: None
    on_suggestion_start: Callable[[int], None] = lambda gid: None
    on_token: Callable[[int, str], None] = lambda gid, tok: None
    on_suggestion_done: Callable[[int, str, dict], None] = lambda gid, text, m: None
    on_status: Callable[[str], None] = lambda s: None
    on_device: Callable[[str, str], None] = lambda source, name: None
    on_error: Callable[[str], None] = lambda s: None
    on_quota: Callable[[str], None] = lambda s: None


@dataclass
class Session:
    turns: list[Turn] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)


class Engine:
    def __init__(self, settings: Settings, system_prompt: str, cb: Callbacks,
                 stt=None, llm=None, mode_key: str = DEFAULT_MODE):
        self.s = settings
        self.system = system_prompt
        self.mode = mode(mode_key)
        self.cb = cb
        backup = (LocalWhisper(settings.local_stt_model, settings.local_stt_device)
                  if settings.local_fallback else None)
        self.stt = stt or FallbackSTT(GroqClient(settings.groq_api_key, cb.on_quota), backup,
                                      on_switch=cb.on_status)
        self.llm = llm or make_llm(settings)
        self.session = Session()
        # One worker per side: each speaker's pieces stay in order, both sides run in parallel.
        self._stt_pool = {src: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"stt-{src}")
                          for src in ("me", "them")}
        self._llm_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm")
        self._translate_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="translate")
        self.translate_enabled = settings.translate
        self._gen_id = 0
        self._gen_cancel = threading.Event()
        self._gen_lock = threading.Lock()
        self.segmenters = {
            src: Segmenter(src, self._on_utterance, end_silence_ms=settings.end_silence_ms)
            for src in ("me", "them")
        }
        self.capture = Capture(self._on_audio, cb.on_error, on_device=cb.on_device)
        self.running = False
        self.has_notes = True  # the selected brief has text: then Start shows how to open

    # ---- lifecycle -------------------------------------------------------
    def start(self) -> None:
        self.running = True
        self.capture.start(with_mic=self.s.transcribe_me)
        threading.Thread(target=self._warm_up, daemon=True).start()

    def stop(self) -> None:
        self.running = False
        self.capture.stop()
        for seg in self.segmenters.values():
            seg.flush()

    def shutdown(self) -> None:
        self.stop()
        self._gen_cancel.set()
        for pool in self._stt_pool.values():
            pool.shutdown(wait=False, cancel_futures=True)
        self._llm_pool.shutdown(wait=False, cancel_futures=True)
        self._translate_pool.shutdown(wait=False, cancel_futures=True)
        self.stt.close()
        self.llm.close()

    def set_context(self, system_prompt: str, mode_key: str, has_notes: bool = True) -> None:
        """New call type / profile / brief. Applies to the next suggestion, even mid-call."""
        changed = system_prompt != self.system
        self.system, self.mode, self.has_notes = system_prompt, mode(mode_key), has_notes
        if changed and self.running:
            threading.Thread(target=self._prewarm, daemon=True).start()

    def _prewarm(self) -> None:
        prewarm = getattr(self.llm, "prewarm", None)
        try:
            prewarm(self.system) if prewarm else self.llm.warm_up()
        except Exception as e:
            log.warning("prewarm failed: %s", e)

    def _warm_up(self) -> None:
        try:
            self.stt.warm_up()
        except Exception as e:
            self.cb.on_error(f"Can't reach Groq: {e}")
            return
        try:
            # Puts the rules + profile + brief in the model's cache before the first question.
            prewarm = getattr(self.llm, "prewarm", None)
            prewarm(self.system) if prewarm else self.llm.warm_up()
        except Exception as e:
            self.cb.on_error(f"Can't reach {label(self.llm)}: {e}")
            return
        self.cb.on_status("Listening")
        with self.session.lock:
            fresh = not self.session.turns
        if fresh and self.has_notes and self.running:
            self.suggest()  # nobody has spoken yet: how to open, from the notes

    def levels(self) -> dict[str, float]:
        return {src: seg.level for src, seg in self.segmenters.items()}

    # ---- audio -> text ---------------------------------------------------
    def _on_audio(self, source: str, pcm: bytes) -> None:
        self.segmenters[source].feed(pcm)

    def _on_utterance(self, utt: Utterance) -> None:
        self._stt_pool[utt.source].submit(self._transcribe, utt)

    def _transcribe(self, utt: Utterance) -> None:
        t0 = time.monotonic()
        try:
            # An English session is all English: telling Whisper so avoids accent mix-ups.
            language = self.s.language or ("en" if self.mode.key == "english" else None)
            text = self.stt.transcribe(utt.pcm, self.s.stt_model, language)
        except GroqError as e:
            self.cb.on_error(f"Transcription: {e}")
            return
        except Exception as e:
            self.cb.on_error(f"Transcription failed: {e}")
            return
        if not text:
            return
        stt_ms = (time.monotonic() - t0) * 1000
        self.add_turn(Turn(utt.source, text), speech_end=utt.ended_at, stt_ms=stt_ms)

    # ---- text -> suggestion ---------------------------------------------
    def add_turn(self, turn: Turn, speech_end: float | None = None, stt_ms: float = 0.0) -> None:
        with self.session.lock:
            turn.id = len(self.session.turns) + 1
            self.session.turns.append(turn)
        self.cb.on_turn(turn)
        if should_trigger(turn, self.s.min_trigger_words):
            self.suggest(speech_end=speech_end, stt_ms=stt_ms)
        if turn.speaker == "them" and self.translate_enabled and not is_mostly_arabic(turn.text):
            self._translate_pool.submit(self._translate, turn)

    def _translate(self, turn: Turn) -> None:
        try:
            arabic = self.llm.translate(turn.text, TRANSLATE_SYSTEM, self.s.translate_model or None)
        except Exception as e:
            log.warning("translation failed: %s", e)
            return
        if arabic:
            self.cb.on_translation(turn, arabic)

    def suggest(self, speech_end: float | None = None, stt_ms: float = 0.0) -> None:
        """Cancel any running suggestion and start a new one for the latest turns."""
        with self._gen_lock:
            self._gen_cancel.set()
            self._gen_cancel = threading.Event()
            self._gen_id += 1
            gid, cancel = self._gen_id, self._gen_cancel
        with self.session.lock:
            turns = list(self.session.turns)
        # Nothing said yet: suggest how to open the meeting instead.
        user = (build_user_message(turns, other=self.mode.other) if turns
                else build_opening_message(self.mode.other))
        self._llm_pool.submit(self._generate, gid, cancel, user,
                              speech_end or time.monotonic(), stt_ms, not turns)

    def _generate(self, gid: int, cancel: threading.Event, user: str,
                  speech_end: float, stt_ms: float, opening: bool = False) -> None:
        if cancel.is_set():
            return
        self.cb.on_suggestion_start(gid)
        t0 = time.monotonic()
        first_token_at = None
        parts: list[str] = []
        try:
            for tok in self.llm.stream(self.system, user, cancel):
                if first_token_at is None:
                    first_token_at = time.monotonic()
                parts.append(tok)
                self.cb.on_token(gid, tok)
        except LLMError as e:
            self.cb.on_error(f"Suggestion: {e}")
            return
        except Exception as e:
            self.cb.on_error(f"Suggestion failed: {e}")
            return
        if cancel.is_set():
            return
        text = "".join(parts).strip()
        if opening:
            text = "\n".join(line.lstrip(TOPIC_MARK).strip() for line in text.splitlines()).strip()
        if text.startswith(NO_REPLY) and text != NO_REPLY:
            text = text[len(NO_REPLY):].strip()  # "—" and then an answer anyway: keep the answer
            self.cb.on_token(gid, "")
        now = time.monotonic()
        metrics = {
            "llm": label(self.llm),
            "model": self.llm.last_model,
            "speed": getattr(self.llm, "last_speed", "standard"),
            "cache_read": getattr(self.llm, "last_cache_read", None),
            "stt": getattr(self.stt, "active", "groq"),
            "stt_ms": round(stt_ms),
            "llm_first_token_ms": round(((first_token_at or now) - t0) * 1000),
            "speech_end_to_first_token_ms": round(((first_token_at or now) - speech_end) * 1000),
            "total_ms": round((now - speech_end) * 1000),
            "no_reply": text == NO_REPLY,
        }
        log.info("suggestion %d: %s", gid, metrics)
        self.cb.on_suggestion_done(gid, text, metrics)
