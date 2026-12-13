"""Profiles and client briefs: one Markdown file each, picked from lists in the window.

    context/profiles/<name>.md
    context/clients/<name>.md
    context/state.json          last call type, profile, and brief per call type

"client" folders hold any brief: a client's job post, project notes for a team
call, or the topic of an English session. Each call type remembers its own.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .config import CONTEXT_DIR
from .prompt import DEFAULT_MODE, MODES

KINDS = {"profile": "profiles", "client": "clients"}
NO_CLIENT = "(no client)"


def _safe_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().strip(".")
    if not name:
        raise ValueError("Name can't be empty")
    return name[:80]


class ContextStore:
    def __init__(self, root: Path = CONTEXT_DIR):
        self.root = root
        for folder in KINDS.values():
            (root / folder).mkdir(parents=True, exist_ok=True)
        self._migrate_single_files()

    def _dir(self, kind: str) -> Path:
        return self.root / KINDS[kind]

    def _migrate_single_files(self) -> None:
        """Earlier versions kept one context/profile.md and one context/client.md."""
        old_profile, old_client = self.root / "profile.md", self.root / "client.md"
        if old_profile.exists() and not self.names("profile"):
            text = old_profile.read_text(encoding="utf-8")
            match = re.search(r"^Name:\s*(.+)$", text, re.M)
            self.write("profile", match.group(1) if match else "My profile", text)
            old_profile.unlink()
        if old_client.exists() and not self.names("client"):
            text = old_client.read_text(encoding="utf-8").strip()
            if text:
                self.write("client", "First client", text)
            old_client.unlink()

    def names(self, kind: str) -> list[str]:
        return sorted(p.stem for p in self._dir(kind).glob("*.md"))

    def read(self, kind: str, name: str | None) -> str:
        if not name or name == NO_CLIENT:
            return ""
        path = self._dir(kind) / f"{_safe_name(name)}.md"
        return path.read_text(encoding="utf-8").strip() if path.exists() else ""

    def write(self, kind: str, name: str, text: str) -> str:
        name = _safe_name(name)
        (self._dir(kind) / f"{name}.md").write_text(text.strip() + "\n", encoding="utf-8")
        return name

    def template(self, kind: str) -> str:
        example = self.root / f"{kind}.example.md"
        return example.read_text(encoding="utf-8") if example.exists() else ""

    # ---- last selection ---------------------------------------------------
    def _state_path(self) -> Path:
        return self.root / "state.json"

    def _raw_state(self) -> dict:
        try:
            state = json.loads(self._state_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
        return state if isinstance(state, dict) else {}

    def selected(self) -> dict[str, str]:
        raw = self._raw_state()
        mode = raw.get("mode") if raw.get("mode") in MODES else DEFAULT_MODE
        profiles = self.names("profile")
        profile = raw.get("profile") if raw.get("profile") in profiles else (profiles[0] if profiles else "")
        # Older state files had one "client" for everything; it belongs to client calls.
        client = raw.get(f"client@{mode}", raw.get("client") if mode == DEFAULT_MODE else NO_CLIENT)
        if client not in self.names("client"):
            client = NO_CLIENT
        return {"mode": mode, "profile": profile, "client": client}

    def select(self, kind: str, name: str) -> None:
        raw = self._raw_state()
        if kind == "client":
            raw[f"client@{self.selected()['mode']}"] = name
        else:
            raw[kind] = name
        self._state_path().write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

    def current_texts(self) -> tuple[str, str]:
        state = self.selected()
        return self.read("profile", state["profile"]), self.read("client", state["client"])
