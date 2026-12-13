"""Save every meeting's conversation to a Markdown file, line by line.

    context/transcripts/<date> <time> - <brief>.md

A file starts at the first line said after Start, so an empty Start leaves no file.
Each line is written and flushed at once: a crash or a closed window loses nothing.
"""
from __future__ import annotations

import re
import threading
from datetime import datetime, timedelta
from pathlib import Path

from .config import CONTEXT_DIR

TRANSCRIPTS_DIR = CONTEXT_DIR / "transcripts"
SAME_MEETING = timedelta(minutes=20)  # Start again within this, same notes: same file


def _file_name(when: datetime, title: str) -> str:
    title = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title).strip().strip(".")[:80] or "Meeting"
    return f"{when:%Y-%m-%d %H%M} - {title}.md"


class TranscriptLog:
    def __init__(self, root: Path = TRANSCRIPTS_DIR):
        self.root = root
        self.path: Path | None = None
        self._header: tuple[str, str, str] = ("Meeting", "", "")
        self._last = datetime.min
        self._lock = threading.Lock()

    def begin(self, title: str, call_type: str = "", profile: str = "") -> None:
        """Start (again). Same notes and a recent last line: keep the file. Else the next line opens a new one."""
        header = (title or "Meeting", call_type, profile)
        with self._lock:
            if header != self._header or datetime.now() - self._last > SAME_MEETING:
                self.path = None
            self._header = header

    def end(self) -> Path | None:
        """Close the meeting; returns its file, if anything was said."""
        with self._lock:
            path, self.path = self.path, None
            return path

    def turn(self, who: str, text: str) -> None:
        text = " ".join(text.split())
        if text:
            self._write(f"**{datetime.now():%H:%M:%S} {who}:** {text}\n\n")

    def suggestion(self, text: str) -> None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if lines:
            self._write("".join(f"> {line}  \n" for line in lines) + "\n")

    def _write(self, chunk: str) -> None:
        with self._lock:
            if self.path is None:
                self.path = self._open()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(chunk)
            self._last = datetime.now()

    def _open(self) -> Path:
        now = datetime.now()
        self.root.mkdir(parents=True, exist_ok=True)
        title, call_type, profile = self._header
        path = self.root / _file_name(now, title)
        n = 2
        while path.exists():  # two meetings started in the same minute
            path = self.root / _file_name(now, f"{title} ({n})")
            n += 1
        info = " · ".join(x for x in (call_type, f"{now:%Y-%m-%d %H:%M}",
                                      f"Profile: {profile}" if profile else "") if x)
        path.write_text(f"# {title}\n\n{info}\n\nLines starting with > are what the copilot suggested.\n\n",
                        encoding="utf-8")
        return path
