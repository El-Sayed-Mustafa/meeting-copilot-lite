"""The window.

    ┌ Meeting Copilot   [Client call | Team call | English session]     ⚡ Fast  On top  [Start] ┐
    │ Profile ▾ ✎ +    Brief ▾ ✎ +                                         You ▬▬   Client ▬▬        │
    ├──────────────────────────┬───────────────────────────────────────────────────────────────────┤
    │ SAY THIS                                   ● Ready      Hold   Suggest now   Copy          │
    │                          │ one sentence per line, big                                         │
    │                          │ timings                                                            │
    │                          │ ▸ Conversation (transcript)                                        │
    │                          │ [ type what they said … ]                                          │
    └──────────────────────────┴───────────────────────────────────────────────────────────────────┘
      status                                                                         Groq quota
"""
from __future__ import annotations

import html
import re
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QGuiApplication, QKeySequence, QShortcut, QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QMainWindow, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSizePolicy,
    QSplitter,
    QStatusBar, QTextBrowser, QToolButton, QVBoxLayout, QWidget,
)

from . import prepare
from .contexts import NO_CLIENT, ContextStore
from .llm import label as llm_label, prep_model
from .engine import Callbacks, Engine
from .transcripts import TRANSCRIPTS_DIR, TranscriptLog
from .prompt import FIX_MARK, MODES, NO_REPLY, TOPIC_MARK, Turn, is_mostly_arabic, mode, system_prompt

C = {
    "bg": "#0e1014", "card": "#161920", "card2": "#1c2029", "line": "#262b36", "text": "#e9ebef",
    "muted": "#8b93a3", "dim": "#5f6776", "green": "#3ccf91", "green_bg": "#122219",
    "green_line": "#1f4a35", "blue": "#6cb6ff", "amber": "#f5c26b", "red": "#ff7b72",
}

STYLE = f"""
* {{ font-family: 'Segoe UI'; font-size: 10pt; color: {C['text']}; }}
QMainWindow, QWidget#root {{ background: {C['bg']}; }}
QFrame#card {{ background: {C['card']}; border: 1px solid {C['line']}; border-radius: 12px; }}
QFrame#say {{ background: {C['green_bg']}; border: 1px solid {C['green_line']}; border-radius: 12px; }}
QLabel {{ background: transparent; }}
QLabel#brand {{ font-size: 12pt; font-weight: 700; }}
QLabel#muted {{ color: {C['muted']}; }}
QLabel#cap {{ color: {C['muted']}; font-size: 8.5pt; font-weight: 600; letter-spacing: 1px; }}
QLabel#saycap {{ color: {C['green']}; font-size: 8.5pt; font-weight: 700; letter-spacing: 1px; }}
QLabel#meta {{ color: {C['dim']}; font-size: 8.5pt; }}
QLabel#pill {{ border-radius: 9px; padding: 2px 10px; font-size: 8.5pt; font-weight: 600;
              background: {C['card2']}; color: {C['muted']}; }}
QLabel#pill[state="busy"] {{ background: #2a2412; color: {C['amber']}; }}
QLabel#pill[state="ready"] {{ background: #12301f; color: {C['green']}; }}
QLabel#pill[state="error"] {{ background: #331816; color: {C['red']}; }}
QPushButton {{ background: {C['card2']}; border: 1px solid {C['line']}; border-radius: 8px; padding: 6px 12px; }}
QPushButton:hover {{ background: #252a35; }}
QPushButton:pressed {{ background: #1a1e26; }}
QPushButton:checked {{ background: #2a2412; color: {C['amber']}; border-color: #5a4a20; font-weight: 600; }}
QPushButton#start {{ background: {C['green']}; color: #06130c; border: none; font-weight: 700; padding: 7px 18px; }}
QPushButton#start:hover {{ background: #52dca2; }}
QPushButton#start[running="true"] {{ background: #c2453c; color: white; }}
QPushButton#small {{ padding: 5px 10px; }}
QPushButton#seg {{ border-radius: 0; padding: 6px 14px; background: {C['card']}; color: {C['muted']}; }}
QPushButton#seg[pos="first"] {{ border-top-left-radius: 8px; border-bottom-left-radius: 8px; }}
QPushButton#seg[pos="last"] {{ border-top-right-radius: 8px; border-bottom-right-radius: 8px; }}
QPushButton#seg:checked {{ background: #22303a; color: {C['blue']}; border-color: #2f4a5e; font-weight: 600; }}
QComboBox {{ background: {C['card2']}; border: 1px solid {C['line']}; border-radius: 8px; padding: 5px 10px; }}
QComboBox QAbstractItemView {{ background: {C['card2']}; border: 1px solid {C['line']}; selection-background-color: #2a3442; }}
QCheckBox {{ spacing: 6px; color: {C['muted']}; }}
QCheckBox::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid {C['line']}; background: {C['card2']}; }}
QCheckBox::indicator:checked {{ background: {C['green']}; border-color: {C['green']}; }}
QTextBrowser, QPlainTextEdit, QLineEdit {{ background: transparent; border: none; selection-background-color: #2a4a3a; }}
QLineEdit#manual {{ background: {C['card2']}; border: 1px solid {C['line']}; border-radius: 8px; padding: 7px 10px; }}
QLineEdit#manual:focus {{ border-color: #2f4a5e; }}
QToolButton {{ background: transparent; border: none; color: {C['muted']}; font-weight: 600; padding: 2px 0; }}
QToolButton:hover {{ color: {C['text']}; }}
QProgressBar {{ background: {C['card2']}; border: none; border-radius: 3px; max-height: 6px; min-height: 6px; }}
QProgressBar::chunk {{ background: {C['green']}; border-radius: 3px; }}
QSplitter::handle {{ background: transparent; width: 10px; height: 10px; }}
QStatusBar {{ background: {C['bg']}; color: {C['dim']}; font-size: 8.5pt; }}
QStatusBar QLabel {{ color: {C['dim']}; font-size: 8.5pt; padding: 0 6px; }}
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #2c323e; border-radius: 4px; min-height: 30px; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QDialog {{ background: {C['card']}; }}
QDialog QLineEdit, QDialog QPlainTextEdit {{ background: {C['card2']}; border: 1px solid {C['line']}; border-radius: 8px; padding: 6px; }}
"""

# Sentence end followed by the next sentence; split there so every sentence gets its own line.
_SENTENCE_BREAK = re.compile(r"(?<=[.!?؟])\s+(?=[\"'(]?[A-Z؀-ۿ0-9])")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "mr.", "mrs.", "ms.", "dr.", "approx.")


def _sentences(line: str) -> list[str]:
    out, start = [], 0
    for m in _SENTENCE_BREAK.finditer(line):
        before = line[start:m.start()].split()
        if before and before[-1].lower() in _ABBREVIATIONS:
            continue
        out.append(line[start:m.start()])
        start = m.end()
    out.append(line[start:])
    return [s for s in out if s.strip()]


def format_suggestion(text: str, earlier: bool = False) -> str:
    """Suggestion text -> HTML: one sentence per line, topic lines as small headings,
    an English correction (✎) as a small amber note. `earlier` = a dimmed, smaller copy."""
    size, color = ("12pt", C["muted"]) if earlier else ("16pt", C["text"])
    topic_color = C["dim"] if earlier else C["green"]
    blocks = []
    for raw in text.strip().splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(TOPIC_MARK):
            topic = html.escape(line.lstrip(TOPIC_MARK).strip())
            blocks.append(f'<p style="margin:12px 0 2px 0;color:{topic_color};font-size:10pt;'
                          f'font-weight:700">{topic}</p>')
            continue
        if line.startswith(FIX_MARK):
            fix = html.escape(line.lstrip(FIX_MARK).strip())
            fix_color = C["dim"] if earlier else C["amber"]
            blocks.append(f'<p style="margin:0 0 10px 0;color:{fix_color};font-size:11pt">'
                          f'✎ Better: {fix}</p>')
            continue
        for sentence in _sentences(line):
            direction = "rtl" if is_mostly_arabic(sentence) else "ltr"
            blocks.append(f'<p dir="{direction}" style="margin:0 0 6px 0;font-size:{size};color:{color};line-height:130%">'
                          f'{html.escape(sentence)}</p>')
    return "".join(blocks)


NONE_LABEL = "(none)"


def _placeholder(text: str) -> str:
    return f'<p style="color:{C["dim"]};font-size:12pt">{html.escape(text)}</p>'


class Bridge(QObject):
    turn = Signal(object)
    translation = Signal(object, str)
    started = Signal(int)
    token = Signal(int, str)
    done = Signal(int, str, dict)
    status = Signal(str)
    error = Signal(str)
    quota = Signal(str)
    device = Signal(str, str)


class ContextEditor(QDialog):
    """Edit a profile or brief without leaving the app."""

    def __init__(self, parent, title: str, name: str, text: str, name_editable: bool):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(660, 580)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(8)
        v.addWidget(QLabel("NAME", objectName="cap"))
        self.name = QLineEdit(name, readOnly=not name_editable)
        v.addWidget(self.name)
        v.addSpacing(6)
        v.addWidget(QLabel("DETAILS · only facts you want the copilot to use", objectName="cap"))
        self.text = QPlainTextEdit(text)
        v.addWidget(self.text, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)


class PrepareDialog(QDialog):
    """Before a meeting: say what it's about, add files or a folder, and get the notes written."""
    notes_ready = Signal(str, str)  # notes, error

    def __init__(self, parent, mode_, llm, model: str, thinking: str):
        super().__init__(parent)
        self.mode_, self.llm, self.model, self.thinking = mode_, llm, model, thinking
        self.paths: list[Path] = []
        self.base: Path | None = None
        self.notes = ""
        self.setWindowTitle(f"Prepare {mode_.brief_label.lower()}")
        self.resize(640, 520)
        v = QVBoxLayout(self)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(8)
        v.addWidget(QLabel("NAME", objectName="cap"))
        self.name = QLineEdit(placeholderText="e.g. Osama - Walmart human check")
        v.addWidget(self.name)
        v.addSpacing(6)
        v.addWidget(QLabel("WHAT IT'S ABOUT · who, the topic, what you want from it", objectName="cap"))
        self.about = QPlainTextEdit()
        self.about.setPlaceholderText(
            "e.g. Meeting with my senior Mr. Osama, in English. Topic: the Walmart captcha that isn't "
            "solved after 3 tries. I want his opinion on how to get fewer checks.")
        v.addWidget(self.about, 1)
        row = QHBoxLayout()
        row.addWidget(QPushButton("Add files…", objectName="small", clicked=self._add_files))
        row.addWidget(QPushButton("Add folder…", objectName="small", clicked=self._add_folder))
        self.files_label = _shrinkable(QLabel("No files", objectName="muted"))
        row.addWidget(self.files_label, 1)
        v.addLayout(row)
        note = QLabel(f"Written by {llm_label(llm)} ({model}). The files are sent to it; .env and key files "
                      "are skipped, and keys found in the text are removed.", objectName="meta")
        note.setWordWrap(True)
        v.addWidget(note)
        self.state = QLabel("", objectName="muted")
        self.state.setWordWrap(True)
        v.addWidget(self.state)
        buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.go = buttons.addButton("Write the notes", QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self._start)
        buttons.rejected.connect(self.reject)
        v.addWidget(buttons)
        self.notes_ready.connect(self._done)

    def _show_files(self) -> None:
        self.files_label.setText(f"{len(self.paths)} file(s)" + (f" from {self.base.name}" if self.base else ""))
        self.files_label.setToolTip("\n".join(str(p) for p in self.paths[:40]))

    def _add_files(self) -> None:
        names, _ = QFileDialog.getOpenFileNames(self, "Add files")
        self.paths += [Path(n) for n in names if Path(n) not in self.paths]
        self._show_files()

    def _add_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Add a folder")
        if folder:
            self.base = Path(folder)
            self.paths += [p for p in prepare.folder_files(self.base) if p not in self.paths]
            self._show_files()

    def _start(self) -> None:
        if not self.name.text().strip() or not (self.about.toPlainText().strip() or self.paths):
            self.state.setText("Give it a name, and say what it's about or add files.")
            return
        files, skipped = prepare.collect(self.paths, self.base)
        self.go.setEnabled(False)
        self.state.setText(f"Writing the notes from {len(files)} file(s)"
                           + (f", {skipped} left out (too big or not text)" if skipped else "")
                           + "… about half a minute.")
        user = prepare.message(self.name.text().strip(), self.about.toPlainText(), files)
        system = prepare.system(self.mode_)

        def work():
            try:
                self.notes_ready.emit(self.llm.generate(system, user, model=self.model,
                                                     thinking=self.thinking, max_tokens=12000), "")
            except Exception as e:
                self.notes_ready.emit("", str(e))
        threading.Thread(target=work, daemon=True).start()

    def _done(self, notes: str, error: str) -> None:
        self.go.setEnabled(True)
        if error or not notes:
            self.state.setText(f"Couldn't write the notes: {error or 'empty answer'}")
            return
        self.notes = notes
        self.accept()


def _shrinkable(label: QLabel) -> QLabel:
    """A label whose text may be cut instead of forcing the window wider (full text in its tooltip)."""
    label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
    label.setMinimumWidth(30)  # overrides the text's own minimum, so the window can still shrink
    return label


def _card(name: str = "card") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame(objectName=name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(8)
    return frame, layout


class Window(QMainWindow):
    def __init__(self, engine_factory, store: ContextStore | None = None):
        super().__init__()
        self.setWindowTitle("Meeting Copilot Lite")
        self.resize(980, 780)
        self.store = store or ContextStore()
        self.transcripts = TranscriptLog()
        self.bridge = Bridge()
        self.engine: Engine = engine_factory(Callbacks(
            on_turn=self.bridge.turn.emit,
            on_translation=self.bridge.translation.emit,
            on_suggestion_start=self.bridge.started.emit,
            on_token=self.bridge.token.emit,
            on_suggestion_done=self.bridge.done.emit,
            on_status=self.bridge.status.emit,
            on_error=self.bridge.error.emit,
            on_quota=self.bridge.quota.emit,
            on_device=self.bridge.device.emit,
        ))
        self._current_gid = 0
        self._suggestion_text = ""      # the reply streaming in right now
        self._history: list[str] = []   # finished replies, newest first (older ones shown dimmed)
        self._waiting = False           # a newer reply arrived while paused
        self._build()
        self.bridge.quota.connect(self.quota.setText)
        self.bridge.device.connect(self._on_device)
        self._reload_pickers()
        self._apply_context()
        self._begin_transcript()  # lines typed before Start are kept too
        for sig, slot in ((self.bridge.turn, self._on_turn), (self.bridge.started, self._on_started), (self.bridge.token, self._on_token),
                          (self.bridge.done, self._on_done), (self.bridge.status, self._on_status),
                          (self.bridge.error, self._on_error)):
            sig.connect(slot)
        self._meter_timer = QTimer(self, interval=100, timeout=self._update_meters)
        self._meter_timer.start()
        self._prefs = QSettings("BlueBug", "MeetingCopilotLite")
        geometry = self._prefs.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)  # the size and place you left it at
        self._set_on_top(True)

    # ---- layout ----------------------------------------------------------
    def _build(self) -> None:
        root = QWidget(objectName="root")
        v = QVBoxLayout(root)
        v.setContentsMargins(14, 12, 14, 6)
        v.setSpacing(10)

        # Header: brand, call type, toggles, start.
        head = QHBoxLayout()
        head.setSpacing(10)
        self.mode_group = QButtonGroup(self, exclusive=True)
        seg = QHBoxLayout()
        seg.setSpacing(0)
        self.mode_buttons: dict[str, QPushButton] = {}
        for i, (key, m) in enumerate(MODES.items()):
            btn = QPushButton(m.title.split()[0], objectName="seg", checkable=True)
            btn.setToolTip(m.title)
            btn.setProperty("pos", "first" if i == 0 else "last" if i == len(MODES) - 1 else "mid")
            btn.clicked.connect(lambda _=False, k=key: self._on_mode(k))
            self.mode_group.addButton(btn)
            self.mode_buttons[key] = btn
            seg.addWidget(btn)
        head.addLayout(seg)
        head.addStretch(1)
        self.fast_box = QCheckBox("⚡ Fast", checked=getattr(self.engine.llm, "speed", "") == "fast",
                                  toggled=self._set_fast)
        self.fast_box.setToolTip("Same model, replies about twice as fast, twice the price per reply")
        self.ontop = QCheckBox("On top", checked=True, toggled=self._set_on_top)
        for box in (self.fast_box, self.ontop):
            head.addWidget(box)
        self.fast_box.setVisible(llm_label(self.engine.llm) == "Claude")  # fast mode is a Claude option
        head.addSpacing(6)
        self.start_btn = QPushButton("▶  Start", objectName="start", clicked=self._toggle)
        head.addWidget(self.start_btn)
        v.addLayout(head)

        # Context and meters.
        ctx = QHBoxLayout()
        ctx.setSpacing(6)
        self.pickers: dict[str, QComboBox] = {}
        self.picker_label: dict[str, QLabel] = {}
        for kind, label in (("profile", "Profile"), ("client", "Brief")):
            self.picker_label[kind] = QLabel(label, objectName="muted")
            ctx.addWidget(self.picker_label[kind])
            combo = QComboBox()
            # Don't size to the longest name: that made the window too wide to shrink.
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(10)
            combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            combo.currentTextChanged.connect(lambda name, k=kind: self._on_pick(k, name))
            self.pickers[kind] = combo
            ctx.addWidget(combo)
            edit = QPushButton("Edit", objectName="small", clicked=lambda _=False, k=kind: self._edit(k))
            edit.setToolTip("Edit")
            new = QPushButton("+", objectName="small", clicked=lambda _=False, k=kind: self._new(k))
            new.setToolTip("Add new")
            ctx.addWidget(edit)
            ctx.addWidget(new)
            if kind == "client":
                prep = QPushButton("Prepare…", objectName="small", clicked=self._prepare)
                prep.setToolTip("Write the notes for a meeting from what it's about and your files")
                ctx.addWidget(prep)
            ctx.addSpacing(12)
        v.addLayout(ctx)

        # Level meters on their own thin row; they stretch with the window.
        meters = QHBoxLayout()
        meters.setSpacing(6)
        self.meter: dict[str, QProgressBar] = {}
        self.meter_label: dict[str, QLabel] = {}
        for src, label in (("me", "You"), ("them", "Client")):
            self.meter_label[src] = _shrinkable(QLabel(label, objectName="muted"))
            meters.addWidget(self.meter_label[src], 2)
            bar = QProgressBar(maximum=100, textVisible=False)
            bar.setMinimumWidth(40)
            self.meter[src] = bar
            meters.addWidget(bar, 3)
            meters.addSpacing(10)
        v.addLayout(meters)

        cards = QSplitter(Qt.Vertical, childrenCollapsible=False)

        say, sv = _card("say")
        row = QHBoxLayout()
        row.addWidget(QLabel("SAY THIS", objectName="saycap"))
        row.addSpacing(8)
        self.pill = _shrinkable(QLabel("Idle", objectName="pill"))
        row.addWidget(self.pill)
        row.addStretch(1)
        self.hold_btn = QPushButton("⏸ Hold", checkable=True, toggled=lambda _: self._render())
        self.hold_btn.setToolTip("Freeze this reply while you read it (Ctrl+Space)")
        row.addWidget(self.hold_btn)
        self.suggest_btn = QPushButton("Suggest now", clicked=lambda: self.engine.suggest())
        self.suggest_btn.setToolTip("Ctrl+Enter")
        row.addWidget(self.suggest_btn)
        row.addWidget(QPushButton("Copy", clicked=self._copy))
        sv.addLayout(row)
        self.suggestion = QTextBrowser()
        self.suggestion.setMinimumHeight(80)
        sv.addWidget(self.suggestion, 1)
        self.meta = _shrinkable(QLabel("", objectName="meta"))
        sv.addWidget(self.meta)
        cards.addWidget(say)

        conv, cv = _card()
        self.conv_toggle = QToolButton(text="▾  CONVERSATION", checkable=True, checked=True)
        self.conv_toggle.toggled.connect(self._toggle_transcript)
        conv_row = QHBoxLayout()
        conv_row.addWidget(self.conv_toggle)
        conv_row.addStretch(1)
        saved = QPushButton("Saved meetings", objectName="small", clicked=self._open_transcripts)
        saved.setToolTip("Every meeting is saved as you talk, in context/transcripts")
        conv_row.addWidget(saved)
        cv.addLayout(conv_row)
        self.transcript = QTextBrowser()
        self.transcript.setMinimumHeight(40)
        cv.addWidget(self.transcript, 1)
        self.manual = QLineEdit(objectName="manual")
        self.manual.returnPressed.connect(self._manual_turn)
        cv.addWidget(self.manual)
        cards.addWidget(conv)
        cards.setStretchFactor(0, 5)
        cards.setStretchFactor(1, 2)
        v.addWidget(cards, 1)
        self.setCentralWidget(root)

        bar = QStatusBar(sizeGripEnabled=True)
        self.status = _shrinkable(QLabel("Idle"))
        self.quota = _shrinkable(QLabel("Groq · waiting for first transcription"))
        self.quota.setTextFormat(Qt.PlainText)
        self.quota.setToolTip("Last reported daily request allowance. Keys in one organization share limits.")
        bar.addWidget(self.status, 1)
        bar.addPermanentWidget(self.quota, 1)
        self.setStatusBar(bar)
        self.setStyleSheet(STYLE)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=lambda: self.engine.suggest())
        QShortcut(QKeySequence("Ctrl+Space"), self, activated=self.hold_btn.toggle)

    # ---- call type / profiles / briefs -----------------------------------
    def _mode(self):
        return mode(self.store.selected()["mode"])

    def _on_mode(self, key: str) -> None:
        if key != self.store.selected()["mode"]:
            self.store.select("mode", key)
            self._reload_pickers()
            self._apply_context()

    def _reload_pickers(self) -> None:
        selected = self.store.selected()
        m = mode(selected["mode"])
        self.mode_buttons[m.key].setChecked(True)
        for kind, combo in self.pickers.items():
            combo.blockSignals(True)
            combo.clear()
            names = self.store.names(kind)
            if kind == "client":
                names = [NONE_LABEL] + names
            combo.addItems(names)
            current = selected.get(kind, "")
            combo.setCurrentText(NONE_LABEL if current == NO_CLIENT else current)
            combo.blockSignals(False)
        self.picker_label["client"].setText(m.brief_label)
        self.meter_label["them"].setText(m.other)
        self.manual.setPlaceholderText(f"Type what the {m.other.lower()} said and press Enter")
        if not self._suggestion_text and not self._history:
            self.suggestion.setHtml(_placeholder(f"Suggestions appear here after the {m.other.lower()} speaks."))

    def _brief_name(self, name: str) -> str:
        return NO_CLIENT if name == NONE_LABEL else name

    def _apply_context(self) -> None:
        # Applies immediately, even mid-call; the next suggestion uses it.
        selected = self.store.selected()
        profile, brief = self.store.current_texts()
        self.engine.set_context(system_prompt(profile, brief, selected["mode"]), selected["mode"],
                                has_notes=bool(brief.strip()))

    def _on_pick(self, kind: str, name: str) -> None:
        if name:
            self.store.select(kind, self._brief_name(name) if kind == "client" else name)
            self._apply_context()

    def _edit(self, kind: str) -> None:
        name = self._brief_name(self.pickers[kind].currentText()) if kind == "client" \
            else self.pickers[kind].currentText()
        if not name or name == NO_CLIENT:
            self._new(kind)
            return
        self._open_editor(kind, name, self.store.read(kind, name), name_editable=False)

    def _new(self, kind: str) -> None:
        self._open_editor(kind, "", self.store.template(kind), name_editable=True)

    def _open_editor(self, kind: str, name: str, text: str, name_editable: bool) -> None:
        what = "profile" if kind == "profile" else self._mode().brief_label.lower()
        title = ("Edit " if name else "New ") + what
        dlg = ContextEditor(self, title, name, text, name_editable)
        if dlg.exec() != QDialog.Accepted:
            return
        try:
            saved = self.store.write(kind, dlg.name.text(), dlg.text.toPlainText())
        except ValueError as e:
            QMessageBox.warning(self, title, str(e))
            return
        self.store.select(kind, saved)
        self._reload_pickers()
        self._apply_context()

    def _prepare(self) -> None:
        s = self.engine.s
        dlg = PrepareDialog(self, self._mode(), self.engine.llm, prep_model(s), s.prep_thinking)
        if dlg.exec() != QDialog.Accepted or not dlg.notes:
            return
        # Show the notes before they're used: fix anything wrong, then Save.
        self._open_editor("client", dlg.name.text().strip(), dlg.notes, name_editable=True)

    # ---- actions ---------------------------------------------------------
    def _toggle(self) -> None:
        if self.engine.running:
            self.engine.stop()
            self.start_btn.setText("▶  Start")
            self._set_pill("Stopped", "")
            if self.transcripts.path:
                self.status.setText(f"Saved: {self.transcripts.path.name}")
        else:
            self._apply_context()
            self._begin_transcript()
            self.engine.start()
            self.start_btn.setText("■  Stop")
            self._set_pill("Connecting…", "busy")
        self.start_btn.setProperty("running", self.engine.running)
        self.start_btn.style().polish(self.start_btn)

    def _begin_transcript(self) -> None:
        selected = self.store.selected()
        brief = selected["client"]
        self.transcripts.begin(brief if brief != NO_CLIENT else self._mode().title,
                               self._mode().title, selected["profile"])

    def _open_transcripts(self) -> None:
        TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(TRANSCRIPTS_DIR)))

    def _save(self, write, *args) -> None:
        """Saving must never break the call: show the problem and go on."""
        try:
            write(*args)
        except OSError as e:
            self.status.setStyleSheet(f"color:{C['red']}")
            self.status.setText(f"Couldn't save the transcript: {e}")

    def _manual_turn(self) -> None:
        text = self.manual.text().strip()
        if text:
            self.manual.clear()
            self.engine.add_turn(Turn("them", text))

    def _copy(self) -> None:
        QGuiApplication.clipboard().setText(self._top_text())

    def _set_on_top(self, on: bool) -> None:
        self.setWindowFlag(Qt.WindowStaysOnTopHint, on)
        self.show()

    def _set_fast(self, on: bool) -> None:
        if hasattr(self.engine.llm, "speed"):
            self.engine.llm.speed = "fast" if on else "standard"

    def _toggle_transcript(self, shown: bool) -> None:
        self.transcript.setVisible(shown)
        self.conv_toggle.setText(("▾" if shown else "▸") + "  CONVERSATION")

    def _set_pill(self, text: str, state: str) -> None:
        self.pill.setText(text)
        self.pill.setProperty("state", state)
        self.pill.style().polish(self.pill)

    # ---- engine events ---------------------------------------------------
    def _on_device(self, source: str, name: str) -> None:
        """Show which speaker their voice is coming from (it can change mid-call)."""
        short = name.replace(" [Loopback]", "")
        label = self._mode().other if source == "them" else "You"
        self.meter_label[source].setText(f"{label} · {short[:24]}{'…' if len(short) > 24 else ''}")
        self.meter_label[source].setToolTip(short)

    def _update_meters(self) -> None:
        for src, level in self.engine.levels().items():
            self.meter[src].setValue(int(level * 100))

    def _on_turn(self, turn: Turn) -> None:
        if turn.speaker == "them":
            who, color = self._mode().other, C["blue"]
        else:
            who, color = "You", C["green"]
        self._save(self.transcripts.turn, who, turn.text)
        self._append_line(
            self.transcript, is_mostly_arabic(turn.text),
            f'<span style="color:{color};font-weight:600">{who}</span>'
            f'<span style="color:{C["dim"]}"> · </span>{html.escape(turn.text)}'
        )

    @staticmethod
    def _append_line(browser: QTextBrowser, rtl: bool, inline_html: str) -> None:
        """One line with its own direction (QTextBrowser.append would carry the last one's forward)."""
        cursor = QTextCursor(browser.document())
        cursor.movePosition(QTextCursor.End)
        if not browser.document().isEmpty():
            cursor.insertBlock()
        fmt = QTextBlockFormat()
        fmt.setLayoutDirection(Qt.RightToLeft if rtl else Qt.LeftToRight)
        fmt.setAlignment(Qt.AlignRight if rtl else Qt.AlignLeft)
        fmt.setBottomMargin(5)
        cursor.setBlockFormat(fmt)
        cursor.insertHtml(inline_html)
        bar = browser.verticalScrollBar()
        bar.setValue(bar.maximum())

    # ---- the "Say this" card ---------------------------------------------
    # A new reply never wipes the card before its first words arrive, the last two replies
    # stay below it (dimmed), "no reply needed" leaves the card alone, and Hold freezes it
    # until you're done reading. (No freeze on mouse-over: the mouse rests on this card most
    # of the time, which made every reply look late.)
    def _held(self) -> bool:
        return self.hold_btn.isChecked()

    def _live(self) -> str:
        """The streaming reply, once it is clearly not just the "no reply" dash."""
        text = self._suggestion_text.strip()
        return "" if not text or NO_REPLY.startswith(text) else text

    def _top_text(self) -> str:
        return self._live() or (self._history[0] if self._history else "")

    def _render(self) -> None:
        if self._held():
            if self._waiting:
                self._set_pill("⏸ Paused · newer reply waiting", "busy")
            elif self._history or self._live():
                self._set_pill("⏸ Paused", "")
            return
        if self.pill.text().startswith("⏸"):
            self._set_pill("Ready", "ready")
        self._waiting = False
        live = self._live()
        replies = ([live] if live else []) + self._history
        if not replies:
            return
        parts = [format_suggestion(replies[0])]
        for older in replies[1:3]:
            parts.append(f'<p style="margin:18px 0 6px 0;color:{C["dim"]};font-size:8pt;'
                         f'font-weight:700">EARLIER</p>' + format_suggestion(older, earlier=True))
        self.suggestion.setHtml("".join(parts))

    def _changed(self) -> None:
        if self._held():
            self._waiting = True
        self._render()

    def _on_started(self, gid: int) -> None:
        self._current_gid = gid
        self._suggestion_text = ""
        if not self._held():
            self._set_pill("Thinking…", "busy")

    def _on_token(self, gid: int, tok: str) -> None:
        if gid != self._current_gid:
            return
        self._suggestion_text += tok
        if self._live():
            self._changed()

    def _on_done(self, gid: int, text: str, m: dict) -> None:
        if gid != self._current_gid:
            return
        self._suggestion_text = ""
        if m.get("no_reply") or text.strip() == NO_REPLY:
            if not self._held():
                self._set_pill("Listening", "")
            self._render()
        else:
            self._history = [text.strip()] + self._history[:4]
            self._save(self.transcripts.suggestion, text)
            if not self._held():
                self._set_pill("Ready", "ready")
            self._changed()
        speed = " · ⚡" if m.get("speed") == "fast" else ""
        self.meta.setText(
            f"first words {m['speech_end_to_first_token_ms']} ms after they stopped · "
            f"STT {m['stt_ms']} ms ({m.get('stt', 'groq')}) · {m.get('llm', 'Claude')} {m['llm_first_token_ms']} ms{speed}"
        )

    def _on_status(self, s: str) -> None:
        self.status.setStyleSheet("")
        self.status.setText(s)
        self.status.setToolTip(s)
        if s == "Listening" and self.pill.text() in ("Connecting…", "Idle", "Stopped"):
            self._set_pill("Listening", "")

    def _on_error(self, s: str) -> None:
        self._suggestion_text = ""  # drop a half-written reply; the last full one stays
        self.status.setStyleSheet(f"color:{C['red']}")
        self.status.setText(s)
        self.status.setToolTip(s)
        self._set_pill("Problem", "error")

    def closeEvent(self, e) -> None:
        self._prefs.setValue("geometry", self.saveGeometry())
        self.engine.shutdown()
        super().closeEvent(e)
