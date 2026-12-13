"""Before a meeting: turn "what it's about" + some files into the notes the copilot uses.

The notes come out as plain text in the brief format: who, goal, how I open, background
explained simply, facts, likely questions with answers, next steps. They are saved as a
normal brief, so they can be edited like any other.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

from .prompt import Mode

TEXT_EXT = {".md", ".txt", ".py", ".js", ".ts", ".tsx", ".jsx", ".json", ".csv", ".html", ".css",
            ".yml", ".yaml", ".sql", ".ini", ".toml", ".cfg", ".log", ".sh", ".bat", ".ps1", ".xml"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "dist", "build",
             ".idea", ".vscode", ".pytest_cache", "site-packages"}
# Files that usually hold secrets never leave this PC.
SECRET_NAME = re.compile(r"(^\.env|secret|credential|password|token|\.pem$|\.key$|id_rsa|keys?\.json$)", re.I)
SECRET_TEXT = re.compile(
    r"(sk-[A-Za-z0-9_\-]{16,}|sk-ant-[A-Za-z0-9_\-]{16,}|gsk_[A-Za-z0-9]{16,}|AIza[0-9A-Za-z_\-]{30,}"
    r"|eyJ[A-Za-z0-9_\-]{20,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"
    r"|(?i:(?:password|passwd|api[_-]?key|secret|token)\s*[:=]\s*)\S+)")
PER_FILE = 40_000      # characters
TOTAL = 400_000        # about 100k tokens


def redact(text: str) -> str:
    return SECRET_TEXT.sub("[removed]", text)


def _read(path: Path) -> str | None:
    if path.suffix.lower() not in TEXT_EXT or SECRET_NAME.search(path.name):
        return None
    try:
        data = path.read_bytes()[:PER_FILE * 4]
    except OSError:
        return None
    if b"\x00" in data[:2000]:
        return None
    text = data.decode("utf-8", errors="replace")
    if len(text) > PER_FILE:
        text = text[:PER_FILE] + "\n[... cut ...]"
    return redact(text)


def folder_files(folder: Path) -> list[Path]:
    """Text files under a folder, newest first (the latest version of something matters most)."""
    found = []
    for root, dirs, files in os.walk(folder):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            p = Path(root) / name
            if p.suffix.lower() in TEXT_EXT and not SECRET_NAME.search(name):
                found.append(p)
    return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


def collect(paths: list[Path], base: Path | None = None) -> tuple[list[tuple[str, str]], int]:
    """(name, text) for each readable file until the total limit; and how many were left out."""
    out, total, skipped = [], 0, 0
    for p in paths:
        text = _read(p)
        if text is None:
            skipped += 1
            continue
        if total + len(text) > TOTAL:
            skipped += 1
            continue
        try:
            name = str(p.relative_to(base)) if base else p.name
        except ValueError:
            name = p.name
        out.append((name, text))
        total += len(text)
    return out, skipped


def system(mode: Mode) -> str:
    return f"""You prepare me for a meeting. Write the "{mode.brief_label}" that a live copilot will read while I'm in a {mode.title.lower()}: it suggests what I say, so the notes must explain everything I need, simply and correctly.

Use only what I wrote and the files I attached. Never invent facts, numbers, names or results; when something important is unknown, write it under "To check". Never copy passwords, API keys, tokens or other secrets, even if the files contain them.

Write plain text with these sections, in this order, short lines, no tables, no markdown symbols except "- " for list items:
Meeting: who it's with (names and roles if known), the topic, the language of the meeting.
Goal: what I want from this meeting, in one or two lines.
Opening line: exactly what I say first, a greeting by name and then the problem or my first question, 2 to 4 short sentences.
Background: explain the topic as if to a smart person who forgot the details: what the system or project is, how the relevant part works, in plain words.
The problem / the point: what is happening, since when, what we know, what we tried.
Key facts: names, numbers, versions, settings, file or function names that may come up.
My position: what I propose and why, plus one or two options.
Likely questions and answers: 6 to 12 questions they may ask, each with a short answer.
Next steps: who does what.
To check: what I don't know yet and should not guess in the meeting.

Write the notes in English. Keep the whole thing under 900 words."""


def message(title: str, about: str, files: list[tuple[str, str]]) -> str:
    parts = [f"Meeting: {title}", "", "What it's about, in my words:", about.strip() or "(nothing)"]
    for name, text in files:
        parts += ["", f"===== file: {name} =====", text]
    return "\n".join(parts)
