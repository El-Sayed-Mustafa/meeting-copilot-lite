"""Whisper on this PC (faster-whisper). Backup for when Groq is rate-limited or offline.

Tries the GPU first and falls back to the CPU if CUDA can't load.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path

import numpy as np

from .groq_client import clean_transcript

log = logging.getLogger(__name__)


def _add_cuda_dll_dirs() -> None:
    """The nvidia-cublas/cudnn wheels put their DLLs where Windows doesn't look."""
    if sys.platform != "win32":
        return
    root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    for bin_dir in root.glob("*/bin"):
        os.add_dll_directory(str(bin_dir))
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


class LocalWhisper:
    def __init__(self, model: str = "small", device: str = "auto"):
        self.model_name = model
        self.device_pref = device
        self.device = ""
        self._model = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()  # one transcription at a time on the GPU

    @property
    def ready(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Load the model (first run downloads it). Safe to call from several threads."""
        with self._load_lock:
            if self._model is not None:
                return
            _add_cuda_dll_dirs()
            from faster_whisper import WhisperModel

            # int8_float32, not float16: GTX-class cards (no tensor cores) were ~5x slower at fp16.
            attempts = [("cuda", "int8_float32"), ("cpu", "int8")]
            if self.device_pref in ("cuda", "cpu"):
                attempts = [a for a in attempts if a[0] == self.device_pref]
            last_error = None
            for device, compute_type in attempts:
                try:
                    model = WhisperModel(self.model_name, device=device, compute_type=compute_type)
                    # CUDA libraries load lazily: run a tiny clip so a missing DLL fails here, not mid-call.
                    list(model.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])
                    self._model, self.device = model, device
                    log.info("local whisper %s ready on %s", self.model_name, device)
                    return
                except Exception as e:
                    last_error = e
                    log.warning("local whisper on %s unavailable: %s", device, e)
            raise RuntimeError(f"Local Whisper could not start: {last_error}")

    def transcribe(self, pcm: bytes, model: str | None = None, language: str | None = None) -> str:
        self.load()
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        with self._run_lock:
            segments, _ = self._model.transcribe(
                audio, language=language, beam_size=1,
                vad_filter=False, condition_on_previous_text=False,
            )
            text = " ".join(s.text.strip() for s in segments)
        return clean_transcript(text)

    def warm_up(self) -> None:
        self.load()

    def close(self) -> None:
        self._model = None
