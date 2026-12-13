"""Groq Whisper speech-to-text over a kept-alive HTTP connection.

Claude has no audio input, so transcription stays on Groq: the fastest
hosted Whisper, with a free tier."""
from __future__ import annotations

import io
import re
import threading
import time
import wave
from typing import Callable

import httpx

from .vad import SAMPLE_RATE

BASE = "https://api.groq.com/openai/v1"
DEFAULT_COOLDOWN = 60.0

# Whisper invents these on near-silent audio.
_HALLUCINATIONS = re.compile(
    r"^(thank you\.?|thanks for watching!?|you\.?|bye\.?|\.+|شكرا\.?|اشتركوا في القناة)$", re.I
)


class GroqError(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.retry_after: float | None = None  # seconds, from Groq's retry-after header


def pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def clean_transcript(text: str) -> str:
    text = " ".join(text.split())
    return "" if _HALLUCINATIONS.match(text) else text


class GroqClient:
    def __init__(self, api_key: str, on_quota: Callable[[str], None] = lambda text: None):
        self._on_quota = on_quota
        self._keys = tuple(dict.fromkeys(k.strip() for k in api_key.split(",") if k.strip()))
        if not self._keys:
            raise ValueError("Set at least one key in GROQ_API_KEY")
        self._key_index = 0
        self._retry_at = [0.0] * len(self._keys)
        self._key_lock = threading.Lock()
        self._http = httpx.Client(
            base_url=BASE,
            timeout=httpx.Timeout(20.0, connect=5.0),
            limits=httpx.Limits(max_keepalive_connections=4, keepalive_expiry=120),
        )

    def close(self) -> None:
        self._http.close()

    def warm_up(self) -> None:
        """Open the TLS connection before the first question arrives."""
        self._http.get("/models", headers={"Authorization": f"Bearer {self._keys[0]}"})

    def transcribe(self, pcm: bytes, model: str, language: str | None) -> str:
        data = {"model": model, "response_format": "json", "temperature": "0"}
        if language:
            data["language"] = language
        files = {"file": ("audio.wav", pcm_to_wav(pcm), "audio/wav")}
        attempted = set()
        while True:
            with self._key_lock:
                now = time.monotonic()
                for offset in range(len(self._keys)):
                    index = (self._key_index + offset) % len(self._keys)
                    if index not in attempted and self._retry_at[index] <= now:
                        self._key_index = index
                        break
                else:
                    error = GroqError(429, "All configured Groq keys reached their rate limit.")
                    error.retry_after = max(1.0, min(self._retry_at) - now)
                    raise error
            attempted.add(index)
            r = self._http.post("/audio/transcriptions", data=data, files=files,
                                headers={"Authorization": f"Bearer {self._keys[index]}"})
            if r.is_success or r.status_code == 429:
                remaining = r.headers.get("x-ratelimit-remaining-requests", "")
                limit = r.headers.get("x-ratelimit-limit-requests", "")
                if remaining.isdecimal():
                    count = f"{remaining}/{limit}" if limit.isdecimal() else remaining
                    quota = f"{count} daily requests remaining"
                else:
                    quota = "daily requests remaining unavailable"
                if r.status_code == 429:
                    quota += " · rate limit reached"
                self._on_quota(f"Groq · last response (key {index + 1}) · {quota}")
            try:
                _raise_for(r)
            except GroqError as error:
                if error.status != 429:
                    raise
                with self._key_lock:
                    until = time.monotonic() + (error.retry_after or DEFAULT_COOLDOWN)
                    self._retry_at[index] = max(self._retry_at[index], until)
                continue
            return clean_transcript(r.json().get("text", ""))


def _raise_for(r: httpx.Response) -> None:
    if r.status_code < 400:
        return
    try:
        msg = r.json().get("error", {}).get("message", r.text)
    except ValueError:
        msg = r.text
    if r.status_code == 401:
        msg = "Groq rejected the API key. Check GROQ_API_KEY in .env."
    elif r.status_code == 429:
        msg = "Groq rate limit reached. " + msg
    err = GroqError(r.status_code, msg[:300])
    try:
        err.retry_after = float(r.headers.get("retry-after", ""))
    except ValueError:
        pass
    raise err
