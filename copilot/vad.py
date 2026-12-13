"""Cuts a continuous 16 kHz stream into utterances the moment the speaker pauses."""
from __future__ import annotations

import collections
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import webrtcvad

SAMPLE_RATE = 16_000
FRAME_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2


@dataclass
class Utterance:
    source: str          # "me" or "them"
    pcm: bytes           # 16 kHz mono int16
    ended_at: float      # time.monotonic() when the pause was detected

    @property
    def seconds(self) -> float:
        return len(self.pcm) / 2 / SAMPLE_RATE


class Segmenter:
    """webrtcvad + an energy floor. Starts after ~90 ms of speech, ends after
    `end_silence_ms` of silence, and force-cuts long monologues so the
    transcript (and the suggestion) never waits for a 40-second answer."""

    def __init__(
        self,
        source: str,
        on_utterance: Callable[[Utterance], None],
        end_silence_ms: int = 600,
        aggressiveness: int = 2,
        min_rms: float = 120.0,
        max_seconds: float = 12.0,
        min_speech_seconds: float = 0.25,
    ):
        self.source = source
        self.on_utterance = on_utterance
        self.vad = webrtcvad.Vad(aggressiveness)
        self.min_rms = min_rms
        self.end_frames = max(1, end_silence_ms // FRAME_MS)
        self.max_frames = int(max_seconds * 1000 / FRAME_MS)
        self.min_voiced = int(min_speech_seconds * 1000 / FRAME_MS)
        self._preroll: collections.deque[bytes] = collections.deque(maxlen=10)
        self._voiced_window: collections.deque[bool] = collections.deque(maxlen=5)
        self._frames: list[bytes] = []
        self._silent_run = 0
        self._voiced = 0
        self._active = False
        self._pending = b""
        self.level = 0.0  # 0..1, for the UI meter

    def _is_speech(self, frame: bytes) -> bool:
        samples = np.frombuffer(frame, dtype=np.int16).astype(np.float32)
        rms = float(np.sqrt(np.mean(samples * samples))) if samples.size else 0.0
        self.level = min(1.0, rms / 3000.0)
        return rms >= self.min_rms and self.vad.is_speech(frame, SAMPLE_RATE)

    def feed(self, pcm: bytes) -> None:
        data = self._pending + pcm
        n = len(data) // FRAME_BYTES * FRAME_BYTES
        self._pending = data[n:]
        for i in range(0, n, FRAME_BYTES):
            self._process(data[i:i + FRAME_BYTES])

    def _process(self, frame: bytes) -> None:
        speech = self._is_speech(frame)
        if not self._active:
            self._preroll.append(frame)
            self._voiced_window.append(speech)
            if sum(self._voiced_window) >= 3:
                self._active = True
                self._frames = list(self._preroll)
                self._silent_run = 0
                self._voiced = sum(self._voiced_window)
            return

        self._frames.append(frame)
        self._silent_run = 0 if speech else self._silent_run + 1
        self._voiced += speech
        if self._silent_run >= self.end_frames or len(self._frames) >= self.max_frames:
            self._emit()

    def flush(self) -> None:
        if self._active:
            self._emit()

    def _emit(self) -> None:
        # Trim most of the trailing silence; Whisper hallucinates on it.
        keep = len(self._frames) - max(0, self._silent_run - 3)
        frames = self._frames[:keep]
        voiced = self._voiced
        self._active = False
        self._frames = []
        self._voiced = 0
        self._silent_run = 0
        self._preroll.clear()
        self._voiced_window.clear()
        # Pre-roll and trailing silence don't count: a cough or click isn't an utterance.
        if voiced >= self.min_voiced:
            self.on_utterance(Utterance(self.source, b"".join(frames), time.monotonic()))
