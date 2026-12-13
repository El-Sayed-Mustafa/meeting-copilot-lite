"""Picks the reply writer from the settings: Gemini or Claude, same interface."""
from __future__ import annotations

from .config import Settings

PREP_DEFAULTS = {"gemini": "gemini-3.8-flash", "claude": "claude-opus-5-5"}


def make_llm(s: Settings):
    if s.provider == "gemini":
        from .gemini_llm import GeminiLLM
        return GeminiLLM(s.gemini_api_key, s.gemini_model, s.gemini_thinking, s.max_answer_tokens,
                         s.gemini_endpoint)
    from .claude_llm import ClaudeLLM
    return ClaudeLLM(s.anthropic_api_key, s.llm_model, s.llm_effort, s.max_answer_tokens, s.llm_speed)


def prep_model(s: Settings) -> str:
    """The model that writes the notes before a meeting (quality over speed)."""
    return s.prep_model or PREP_DEFAULTS[s.provider]


def label(llm) -> str:
    """Short name for the window: "Gemini" / "Claude"."""
    return "Gemini" if type(llm).__name__.startswith("Gemini") else "Claude"
