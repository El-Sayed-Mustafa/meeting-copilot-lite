"""Settings come from `.env`; meeting context comes from plain Markdown files."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONTEXT_DIR = ROOT / "context"


@dataclass(frozen=True)
class Settings:
    groq_api_key: str
    anthropic_api_key: str
    stt_model: str
    llm_model: str
    llm_effort: str
    language: str | None  # None = let Whisper auto-detect
    end_silence_ms: int
    min_trigger_words: int
    transcribe_me: bool
    max_answer_tokens: int
    local_fallback: bool = True
    local_stt_model: str = "small"
    local_stt_device: str = "auto"
    translate: bool = False
    translate_model: str = ""  # empty = same as LLM_MODEL
    llm_speed: str = "fast"  # fast mode where the model has it (Opus 5.5); ignored elsewhere
    # Which company writes the suggestions: "gemini" or "claude".
    provider: str = "claude"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"   # live replies: fastest and cheapest
    gemini_thinking: str = "minimal"
    gemini_endpoint: str = ""     # studio / vertex; "" = from the key's shape
    prep_model: str = ""          # writes the notes before a meeting; "" = a sensible default
    prep_thinking: str = "medium"

    @property
    def llm_key(self) -> tuple[str, str]:
        """(name of the key the chosen provider needs, its value)"""
        if self.provider == "gemini":
            return "GEMINI_API_KEY", self.gemini_api_key
        return "ANTHROPIC_API_KEY", self.anthropic_api_key


def load_settings() -> Settings:
    load_dotenv(ROOT / ".env")
    lang = os.getenv("LANGUAGE", "").strip() or None
    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        stt_model=os.getenv("STT_MODEL", "whisper-large-v3-turbo"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "claude-sonnet-5-5"),
        llm_effort=os.getenv("LLM_EFFORT", "low"),
        language=lang,
        end_silence_ms=int(os.getenv("END_SILENCE_MS", "600")),
        min_trigger_words=int(os.getenv("MIN_TRIGGER_WORDS", "3")),
        transcribe_me=os.getenv("TRANSCRIBE_ME", "1") != "0",
        # Room for brief thinking plus a 1-3 sentence reply; the prompt sets the length.
        max_answer_tokens=int(os.getenv("MAX_ANSWER_TOKENS", "4000")),
        local_fallback=os.getenv("LOCAL_FALLBACK", "1") != "0",
        local_stt_model=os.getenv("LOCAL_STT_MODEL", "small"),
        local_stt_device=os.getenv("LOCAL_STT_DEVICE", "auto"),
        translate=os.getenv("TRANSLATE", "0") == "1",
        translate_model=os.getenv("TRANSLATE_MODEL", "").strip(),
        llm_speed=os.getenv("LLM_SPEED", "fast").strip().lower() or "standard",
        provider=_provider(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
        gemini_thinking=os.getenv("GEMINI_THINKING", "minimal").strip().lower(),
        gemini_endpoint=os.getenv("GEMINI_ENDPOINT", "").strip().lower(),
        prep_model=os.getenv("PREP_MODEL", "").strip(),
        prep_thinking=os.getenv("PREP_THINKING", "medium").strip().lower(),
    )


def _provider() -> str:
    """LLM_PROVIDER if set; otherwise Gemini when its key is there, else Claude."""
    chosen = os.getenv("LLM_PROVIDER", "").strip().lower()
    if chosen in ("gemini", "claude"):
        return chosen
    return "gemini" if os.getenv("GEMINI_API_KEY", "").strip() else "claude"
