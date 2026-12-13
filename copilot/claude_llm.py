"""Streams reply suggestions from Claude.

`anthropic` takes ~15 s to import on a cold start, so it is imported on first
use (Start warms it up in the background) instead of before the window opens.

Cost and speed: Sonnet 5.5 by default (half Opus 5.5's price) with thinking off, so the
reply starts at once. Fast mode (2x price) is used only on a model that has it (Opus 5.5)
and when LLM_SPEED=fast.
Fast mode has its own rate limit; when it is hit, the same request goes out at
standard speed right away and fast mode rests for a minute.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Iterator

log = logging.getLogger(__name__)
FAST_REST_SECONDS = 60.0
CREDIT_MESSAGE = "Claude API credit ran out. Add funds at console.anthropic.com > Billing, then Stop and Start."
# Fast mode exists only on these; other models get standard speed without asking.
FAST_MODELS = ("claude-opus-5-5", "claude-fable-5-2", "claude-mythos-5-2")
# A 1-3 sentence spoken reply needs no reasoning pass: skipping it is quicker and cheaper.
NO_THINKING = {"claude-sonnet-5-5": {"type": "between_tools"}}


class LLMError(RuntimeError):
    pass


class ClaudeLLM:
    def __init__(self, api_key: str | None, model: str, effort: str, max_tokens: int,
                 speed: str = "standard"):
        self.api_key = api_key or None
        self._client = None
        self._client_lock = threading.Lock()
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.speed = speed
        self._fast_rest_until = 0.0
        self.last_model = model
        self.last_speed = "standard"
        self.last_cache_read = None

    @property
    def client(self):
        with self._client_lock:
            if self._client is None:
                import anthropic
                # A suggestion that arrives after a back-off is already stale; retries are ours, immediate.
                self._client = anthropic.Anthropic(api_key=self.api_key, max_retries=0, timeout=20.0)
            return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()

    # ---- speed -----------------------------------------------------------
    def _speed(self) -> dict:
        if (self.speed == "fast" and self.model in FAST_MODELS
                and time.monotonic() >= self._fast_rest_until):
            return {"speed": "fast"}
        return {}

    def _should_retry(self, e: Exception, attempt: int, sent_fast: bool) -> bool:
        """Retry once: at standard speed if fast mode refused, or after a dropped connection / server hiccup."""
        import anthropic

        if attempt > 1:
            return False
        status = getattr(e, "status_code", None)
        if sent_fast and status in (429, 400, 403):
            if status == 429:
                self._fast_rest_until = time.monotonic() + FAST_REST_SECONDS
            elif "speed" in str(getattr(e, "message", e)).lower() or status == 403:
                self._fast_rest_until = float("inf")  # not available on this account
            else:
                return False
            log.warning("fast mode unavailable (%s); using standard speed", status)
            return True
        return isinstance(e, anthropic.APIConnectionError) or (status or 0) >= 500

    @staticmethod
    def _error(e: Exception) -> LLMError:
        import anthropic

        if isinstance(e, anthropic.AuthenticationError):
            return LLMError("Claude rejected the API key. Check ANTHROPIC_API_KEY in .env.")
        if isinstance(e, anthropic.RateLimitError):
            return LLMError("Claude rate limit reached. Wait a moment and try again.")
        if isinstance(e, anthropic.APIStatusError) and "credit balance" in str(e.message).lower():
            return LLMError(CREDIT_MESSAGE)
        if isinstance(e, anthropic.APIStatusError):
            return LLMError(f"Claude error {e.status_code}: {e.message}"[:300])
        if isinstance(e, anthropic.APIConnectionError):
            return LLMError("Can't reach Claude. Check your internet connection.")
        return LLMError(str(e)[:300])

    def _request(self, system: str, user: str, max_tokens: int | None = None) -> dict:
        thinking = NO_THINKING.get(self.model)
        return dict(
            **({"thinking": thinking} if thinking else {}),
            model=self.model,
            max_tokens=self.max_tokens if max_tokens is None else max_tokens,
            # Rules + profile + brief stay the same for the whole call, so they're cached.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": self.effort},
            # If a safety classifier declines, the API re-runs on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **self._speed(),
        )

    # ---- calls -----------------------------------------------------------
    def warm_up(self) -> None:
        """Open the TLS connection before the first question arrives."""
        self.client.models.retrieve(self.model)

    def prewarm(self, system: str) -> None:
        """Write the system prompt into Claude's cache (max_tokens=0: no answer, no output billed),
        so the first real suggestion of the call doesn't pay for reading it."""
        import anthropic

        try:
            self.client.beta.messages.create(**self._request(system, ".", max_tokens=0))
        except anthropic.APIStatusError as e:
            log.warning("prewarm failed (%s): %s", e.status_code, e.message)
            if "credit balance" in str(e.message).lower():
                raise LLMError(CREDIT_MESSAGE) from e  # shown in the window at Start
            self.warm_up()

    def generate(self, system: str, user: str, model: str | None = None,
                 thinking: str | None = None, max_tokens: int | None = None) -> str:
        """One full answer, not streamed fast (preparing notes before a meeting)."""
        import anthropic

        try:
            with self.client.with_options(timeout=300.0).messages.stream(
                model=model or self.model,
                max_tokens=max_tokens or 16000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={"effort": thinking or "medium"},
            ) as stream:
                msg = stream.get_final_message()
        except anthropic.APIError as e:
            raise self._error(e) from e
        if msg.stop_reason == "refusal":
            raise LLMError("Claude declined to write these notes.")
        return "".join(b.text for b in msg.content if b.type == "text").strip()

    def translate(self, text: str, system: str, model: str | None = None) -> str:
        """One short, non-streamed call; runs beside the suggestion, never in front of it."""
        import anthropic

        for attempt in (1, 2):
            speed = self._speed()
            try:
                msg = self.client.messages.create(
                    model=model or self.model,
                    max_tokens=2000,
                    system=system,
                    messages=[{"role": "user", "content": text}],
                    output_config={"effort": "low"},
                    **speed,
                )
                break
            except anthropic.APIError as e:
                if self._should_retry(e, attempt, bool(speed)):
                    continue
                raise LLMError(f"Translation failed: {getattr(e, 'message', e)}"[:200])
        if msg.stop_reason == "refusal":
            return ""
        return "".join(b.text for b in msg.content if b.type == "text").strip()

    def stream(self, system: str, user: str, cancelled: threading.Event) -> Iterator[str]:
        import anthropic

        for attempt in (1, 2):
            request = self._request(system, user)
            yielded = False
            try:
                with self.client.beta.messages.stream(**request) as stream:
                    for text in stream.text_stream:
                        if cancelled.is_set():
                            return
                        yielded = True
                        yield text
                    final = stream.get_final_message()
                break
            except anthropic.APIError as e:
                if not yielded and self._should_retry(e, attempt, "speed" in request):
                    continue
                raise self._error(e) from e
        self.last_model = final.model
        usage = getattr(final, "usage", None)
        self.last_speed = getattr(usage, "speed", None) or request.get("speed", "standard")
        self.last_cache_read = getattr(usage, "cache_read_input_tokens", None)
        if final.stop_reason == "refusal":
            raise LLMError("Claude declined to suggest a reply for this turn.")
