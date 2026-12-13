"""Groq first; local Whisper when Groq is rate-limited or unreachable, so the call keeps going."""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import httpx

from .groq_client import DEFAULT_COOLDOWN, GroqError

log = logging.getLogger(__name__)

OFFLINE_COOLDOWN = 20.0


class FallbackSTT:
    def __init__(self, primary, backup, on_switch: Callable[[str], None] = lambda s: None,
                 clock: Callable[[], float] = time.monotonic):
        self.primary = primary
        self.backup = backup
        self.on_switch = on_switch
        self.clock = clock
        self._use_backup_until = 0.0
        self._lock = threading.Lock()

    @property
    def active(self) -> str:
        return "local" if self.clock() < self._use_backup_until else "groq"

    def _switch_to_backup(self, seconds: float, why: str) -> None:
        with self._lock:
            already = self.clock() < self._use_backup_until
            self._use_backup_until = self.clock() + seconds
        if not already:
            log.warning("STT -> local whisper for %.0fs (%s)", seconds, why)
            self.on_switch(f"{why}: transcribing on this PC for ~{seconds:.0f}s")

    def transcribe(self, pcm: bytes, model: str, language: str | None) -> str:
        if self.backup is not None and self.active == "local":
            return self.backup.transcribe(pcm, None, language)
        was_on_backup = self._use_backup_until > 0
        try:
            text = self.primary.transcribe(pcm, model, language)
        except GroqError as e:
            if e.status != 429 or self.backup is None:
                raise
            self._switch_to_backup(e.retry_after or DEFAULT_COOLDOWN, "Groq limit reached")
            return self.backup.transcribe(pcm, None, language)
        except (httpx.ConnectError, httpx.TimeoutException) as e:
            if self.backup is None:
                raise
            self._switch_to_backup(OFFLINE_COOLDOWN, "Groq unreachable")
            return self.backup.transcribe(pcm, None, language)
        if was_on_backup:
            with self._lock:
                back = self._use_backup_until > 0
                self._use_backup_until = 0.0
            if back:
                self.on_switch("Back on Groq")
        return text

    def warm_up(self) -> None:
        self.primary.warm_up()
        if self.backup is not None:
            # Load the local model in the background so a switch mid-call is instant.
            threading.Thread(target=self._load_backup, daemon=True, name="local-whisper-load").start()

    def _load_backup(self) -> None:
        try:
            self.backup.warm_up()
        except Exception as e:
            log.warning("local whisper backup unavailable: %s", e)
            self.on_switch(f"Local Whisper backup unavailable ({e})")

    def close(self) -> None:
        self.primary.close()
        if self.backup is not None:
            self.backup.close()
