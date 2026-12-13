"""Entry point: python app.py"""
import logging
import sys

from PySide6.QtWidgets import QApplication, QMessageBox

from copilot.config import ROOT, load_settings
from copilot.contexts import ContextStore
from copilot.engine import Engine
from copilot.prompt import system_prompt
from copilot.ui import Window


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        # pythonw (the desktop shortcut) has no console, so only log to stderr when there is one.
        handlers=[logging.FileHandler(ROOT / "copilot.log", encoding="utf-8")]
        + ([logging.StreamHandler()] if sys.stderr else []),
    )
    app = QApplication(sys.argv)
    settings = load_settings()
    missing = [name for name, value in (settings.llm_key,
                                        ("GROQ_API_KEY", settings.groq_api_key)) if not value]
    if missing:
        QMessageBox.critical(None, "Meeting Copilot Lite",
                             f"{' and '.join(missing)} missing.\n\n"
                             "Copy .env.example to .env and put your keys in it.")
        return 1
    store = ContextStore()
    mode_key = store.selected()["mode"]
    system = system_prompt(*store.current_texts(), mode_key)
    win = Window(lambda cb: Engine(settings, system, cb, mode_key=mode_key), store)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
