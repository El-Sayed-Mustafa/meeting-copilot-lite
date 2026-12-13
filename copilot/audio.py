"""Your microphone plus the loopback of every speaker device.

Meet/Zoom don't always play on the Windows default device: a Bluetooth headset
used as a mic switches to its separate "Hands-Free" device. So the client side
listens to all speakers and follows whichever one is actually playing.
Everything is converted to 16 kHz mono int16.

PortAudio initialisation is not thread-safe, so one PyAudio instance owns all
streams and they run in callback mode (no blocking reads on a silent loopback).
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np
import pyaudiowpatch as pa

from .vad import SAMPLE_RATE

log = logging.getLogger(__name__)
LABEL = {"them": "Client audio", "me": "Microphone"}
GAP_TICK = 0.05  # seconds


def to_16k_mono(raw: bytes, channels: int, rate: int) -> bytes:
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    if channels > 1:
        x = x[: x.size // channels * channels].reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE and x.size:
        if rate % SAMPLE_RATE == 0:
            k = rate // SAMPLE_RATE
            x = x[: x.size // k * k].reshape(-1, k).mean(axis=1)
        else:
            n_out = int(x.size * SAMPLE_RATE / rate)
            x = np.interp(np.linspace(0, x.size - 1, n_out), np.arange(x.size), x)
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def describe_devices() -> dict[str, str]:
    p = pa.PyAudio()
    try:
        wasapi = p.get_host_api_info_by_type(pa.paWASAPI)
        mic = p.get_device_info_by_index(wasapi["defaultInputDevice"])["name"]
        loop = p.get_default_wasapi_loopback()["name"]
        return {"me": mic, "them": loop}
    finally:
        p.terminate()


class LoopbackFollower:
    """Picks which speaker device is "the client" right now.

    Sticks with the current device while it plays; switches to another one as
    soon as that one has sound and the current one has been quiet for a moment.
    """

    def __init__(self, preferred: str, quiet_switch_after: float = 0.4, min_rms: float = 150.0):
        self.active = preferred
        self.quiet_switch_after = quiet_switch_after
        self.min_rms = min_rms
        self._last_sound: dict[str, float] = {}

    def accept(self, device: str, pcm: bytes, now: float) -> tuple[bool, bool]:
        """Returns (pass this audio on, switched to this device)."""
        x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
        loud = x.size > 0 and float(np.sqrt(np.mean(x * x))) >= self.min_rms
        if loud:
            self._last_sound[device] = now
        if device == self.active:
            return True, False
        active_quiet_for = now - self._last_sound.get(self.active, float("-inf"))
        if loud and active_quiet_for >= self.quiet_switch_after:
            self.active = device
            return True, True
        return False, False


class Capture:
    """Opens the mic and every speaker loopback, and hands 16 kHz PCM to `sink(source, pcm)`.

    `sink` runs on PortAudio's callback threads, so it must be quick."""

    def __init__(self, sink: Callable[[str, bytes], None], on_error: Callable[[str], None],
                 on_device: Callable[[str, str], None] = lambda source, name: None):
        self.sink = sink
        self.on_error = on_error
        self.on_device = on_device
        self._pa: pa.PyAudio | None = None
        self._streams: dict[str, pa.Stream] = {}   # "me", "them:<device index>"
        self._stop = threading.Event()
        self._watchdog: threading.Thread | None = None
        self._last_data: dict[str, float] = {}     # per logical source: "me" / "them"
        self._lock = threading.Lock()
        self._follower: LoopbackFollower | None = None
        self.devices: dict[str, str] = {}

    def start(self, with_mic: bool = True) -> None:
        self.stop()
        self._stop.clear()
        self._pa = pa.PyAudio()
        try:
            default = self._pa.get_default_wasapi_loopback()
            loopbacks = list(self._pa.get_loopback_device_info_generator())
        except Exception as e:
            log.exception("no loopback devices")
            self.on_error(f"{LABEL['them']}: no speaker device found ({e})")
            default, loopbacks = None, []
        self._follower = LoopbackFollower(default["name"] if default else "")
        for dev in loopbacks:
            try:
                self._streams[f"them:{dev['index']}"] = self._open("them", dev)
            except Exception as e:
                log.warning("[them] skipping %s: %s", dev["name"], e)
        if loopbacks and not any(k.startswith("them") for k in self._streams):
            self.on_error(f"{LABEL['them']}: could not open any speaker device")
        if default:
            self.devices["them"] = default["name"]
            self.on_device("them", default["name"])
        if with_mic:
            try:
                wasapi = self._pa.get_host_api_info_by_type(pa.paWASAPI)
                mic = self._pa.get_device_info_by_index(wasapi["defaultInputDevice"])
                self._streams["me"] = self._open("me", mic)
                self.devices["me"] = mic["name"]
            except Exception as e:
                log.exception("[me] could not open device")
                self.on_error(f"{LABEL['me']}: could not open device ({e})")
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="cap-watchdog")
        self._watchdog.start()

    def _open(self, source: str, dev: dict) -> pa.Stream:
        channels = max(1, min(2, int(dev["maxInputChannels"])))
        rate = int(dev["defaultSampleRate"])
        name = dev["name"]

        def callback(in_data, frame_count, time_info, status):
            try:
                pcm = to_16k_mono(in_data, channels, rate)
                with self._lock:
                    now = time.monotonic()
                    if source == "them":
                        passed, switched = self._follower.accept(name, pcm, now)
                        if switched:
                            self.devices["them"] = name
                            log.info("[them] now following %s", name)
                            self.on_device("them", name)
                        if not passed:
                            return (None, pa.paContinue)
                    self._last_data[source] = now
                    self.sink(source, pcm)
            except Exception:
                log.exception("[%s] sink failed", source)
            return (None, pa.paContinue)

        stream = self._pa.open(
            format=pa.paInt16, channels=channels, rate=rate, input=True,
            input_device_index=dev["index"], frames_per_buffer=rate // 50,  # 20 ms
            stream_callback=callback,
        )
        self._last_data[source] = time.monotonic()
        log.info("[%s] capturing %s @ %d Hz x%d", source, name, rate, channels)
        return stream

    def _watch(self) -> None:
        """Fill loopback gaps with silence and report sources that die mid-call.

        WASAPI loopback delivers *nothing* while nothing is playing, so without
        the filler the VAD would never see the pause that ends the client's turn.
        """
        reported: set[str] = set()
        ticks = 0
        sources = {key.split(":")[0] for key in self._streams}
        while not self._stop.wait(GAP_TICK):
            now = time.monotonic()
            with self._lock:
                for source in sources:
                    gap = now - self._last_data.get(source, now)
                    if gap >= GAP_TICK:
                        self._last_data[source] = now
                        self.sink(source, bytes(int(gap * SAMPLE_RATE) * 2))
            ticks += 1
            if ticks % 20:
                continue
            alive = {}
            for key, stream in list(self._streams.items()):
                try:
                    alive[key] = stream.is_active()
                except Exception:
                    alive[key] = False
            for source in sources:
                keys = [k for k in alive if k.split(":")[0] == source]
                if keys and not any(alive[k] for k in keys) and source not in reported:
                    reported.add(source)
                    self.on_error(f"{LABEL[source]} stopped ({self.devices.get(source, '?')}). "
                                  "Press Stop, then Start to reconnect.")

    def stop(self) -> None:
        self._stop.set()
        if self._watchdog:
            self._watchdog.join(timeout=2)
            self._watchdog = None
        for stream in self._streams.values():
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                log.exception("closing stream")
        self._streams.clear()
        if self._pa:
            self._pa.terminate()
            self._pa = None
