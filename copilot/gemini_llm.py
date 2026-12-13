"""Streams reply suggestions from Google Gemini (REST, no extra SDK: httpx is already here).

Same interface as ClaudeLLM, so the engine doesn't care which one runs:
    stream(system, user, cancelled) -> text pieces
    generate(system, user, ...)      -> one full answer (preparing notes before a meeting)
    translate(text, system, model)   -> one short answer
    warm_up() / prewarm(system) / close()

Two doors to the same models:
    studio  Gemini API (AI Studio keys, "AIza..."), paid from AI Studio prepaid credit
    vertex  Vertex AI on Google Cloud (Cloud keys, "AQ...."), paid from the Cloud project,
            Google Cloud free-trial credit included

Gemini caches a repeated prompt start by itself ("implicit caching"), so the rules +
profile + notes, which stay the same for the whole call, get cheaper after the first reply.
"""
from __future__ import annotations

import json
import logging
import threading
from typing import Iterator

import httpx

from .claude_llm import LLMError

log = logging.getLogger(__name__)
BASES = {
    "studio": "https://generativelanguage.googleapis.com/v1beta",
    "vertex": "https://aiplatform.googleapis.com/v1/publishers/google",
}


def endpoint_for(api_key: str, chosen: str = "") -> str:
    if chosen in BASES:
        return chosen
    return "studio" if api_key.startswith("AIza") else "vertex"


class GeminiLLM:
    def __init__(self, api_key: str | None, model: str, thinking: str, max_tokens: int,
                 endpoint: str = ""):
        self.api_key = api_key or ""
        self.endpoint = endpoint_for(self.api_key, endpoint)
        self.model = model
        self.thinking = thinking  # minimal / low / medium / high ("" = the model's default)
        self.max_tokens = max_tokens
        self._client: httpx.Client | None = None
        self._client_lock = threading.Lock()
        self.last_model = model
        self.last_speed = "standard"
        self.last_cache_read: int | None = None

    @property
    def client(self) -> httpx.Client:
        with self._client_lock:
            if self._client is None:
                self._client = httpx.Client(
                    base_url=BASES[self.endpoint], headers={"x-goog-api-key": self.api_key},
                    timeout=httpx.Timeout(30.0, connect=5.0))
            return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    # ---- request ---------------------------------------------------------
    def _body(self, system: str, user: str, max_tokens: int | None, thinking: str | None) -> dict:
        config: dict = {"maxOutputTokens": max_tokens or self.max_tokens}
        level = self.thinking if thinking is None else thinking
        if level:
            config["thinkingConfig"] = {"thinkingLevel": level}
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": config,
        }

    @staticmethod
    def _error(status: int, body: str) -> LLMError:
        try:
            message = json.loads(body)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            message = body
        if "has not been used in project" in message or "is disabled" in message:
            return LLMError("The Gemini API is turned off for this key's project. Turn it on in Google Cloud, "
                            "or make the key in AI Studio: https://aistudio.google.com/apikey")
        if status in (401, 403) or "API key" in message:
            return LLMError("Gemini rejected the API key. Check GEMINI_API_KEY in .env.")
        if status == 402 or "billing" in message.lower():
            return LLMError("Gemini credit ran out. Add credit (AI Studio or the Google Cloud project's billing).")
        if status == 429:
            return LLMError("Gemini limit reached (requests or quota). Wait a moment, or check billing in AI Studio.")
        return LLMError(f"Gemini error {status}: {message}"[:300])

    @staticmethod
    def _texts(chunk: dict) -> tuple[list[str], str | None]:
        """Answer text in one response chunk (thought summaries skipped) and its finish reason."""
        if chunk.get("promptFeedback", {}).get("blockReason"):
            raise LLMError("Gemini declined to suggest a reply for this turn.")
        candidates = chunk.get("candidates") or [{}]
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        return [p["text"] for p in parts if p.get("text") and not p.get("thought")], cand.get("finishReason")

    def _note_usage(self, chunk: dict) -> None:
        usage = chunk.get("usageMetadata")
        if usage:
            self.last_cache_read = usage.get("cachedContentTokenCount", 0)
        self.last_model = chunk.get("modelVersion") or self.model

    # ---- calls -----------------------------------------------------------
    def warm_up(self) -> None:
        """Open the connection before the first question arrives (and check the key). Free."""
        r = self.client.post(f"/models/{self.model}:countTokens",
                             json={"contents": [{"role": "user", "parts": [{"text": "hi"}]}]})
        if r.status_code != 200:
            raise self._error(r.status_code, r.text)

    def prewarm(self, system: str) -> None:
        self.warm_up()

    def stream(self, system: str, user: str, cancelled: threading.Event) -> Iterator[str]:
        body = self._body(system, user, None, None)
        for attempt in (1, 2):
            yielded = False
            try:
                with self.client.stream("POST", f"/models/{self.model}:streamGenerateContent",
                                        params={"alt": "sse"}, json=body) as r:
                    if r.status_code != 200:
                        r.read()
                        if attempt == 1 and r.status_code >= 500:
                            continue
                        raise self._error(r.status_code, r.text)
                    finish = None
                    for line in r.iter_lines():
                        if cancelled.is_set():
                            return
                        if not line.startswith("data:"):
                            continue
                        chunk = json.loads(line[5:])
                        texts, finish = self._texts(chunk)
                        self._note_usage(chunk)
                        for t in texts:
                            yielded = True
                            yield t
                    if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII") and not yielded:
                        raise LLMError("Gemini declined to suggest a reply for this turn.")
                    return
            except httpx.TransportError as e:
                if attempt == 1 and not yielded:
                    continue
                raise LLMError("Can't reach Gemini. Check your internet connection.") from e

    def generate(self, system: str, user: str, model: str | None = None,
                 thinking: str | None = None, max_tokens: int | None = None) -> str:
        """One full answer, not streamed (preparing notes, translating)."""
        body = self._body(system, user, max_tokens, thinking)
        name = model or self.model
        try:
            r = self.client.post(f"/models/{name}:generateContent", json=body,
                                 timeout=httpx.Timeout(180.0, connect=5.0))
        except httpx.TransportError as e:
            raise LLMError("Can't reach Gemini. Check your internet connection.") from e
        if r.status_code != 200:
            raise self._error(r.status_code, r.text)
        data = r.json()
        texts, finish = self._texts(data)
        if not texts and finish not in (None, "STOP", "MAX_TOKENS"):
            raise LLMError(f"Gemini returned no text ({finish}).")
        return "".join(texts).strip()

    def translate(self, text: str, system: str, model: str | None = None) -> str:
        return self.generate(system, text, model=model, max_tokens=2000)
