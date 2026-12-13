"""Measure real latency without a call: python bench.py

Synthesises a client question with Windows' built-in voice, then times
Groq STT and Claude's time to the first suggested word, a few times in a row.
"""
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

from copilot.claude_llm import LLMError
from copilot.llm import make_llm
from copilot.config import load_settings
from copilot.contexts import ContextStore
from copilot.groq_client import GroqClient, GroqError
from copilot.prompt import Turn, build_user_message, system_prompt

QUESTION = ("Thanks for joining. So we have sales data in three different Excel files. "
            "How would you approach building a dashboard for us, and how long would it take?")


def synthesize(text: str) -> bytes:
    out = Path(tempfile.gettempdir()) / "mcl_bench.wav"
    ps = (
        "Add-Type -AssemblyName System.Speech;"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer;"
        "$f = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
        "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,"
        "[System.Speech.AudioFormat.AudioChannel]::Mono);"
        f"$s.SetOutputToWaveFile('{out}', $f); $s.Speak('{text}'); $s.Dispose()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    with wave.open(str(out), "rb") as w:
        return w.readframes(w.getnframes())


def main() -> int:
    s = load_settings()
    if not (s.groq_api_key and s.anthropic_api_key):
        print("ANTHROPIC_API_KEY and GROQ_API_KEY must both be set in .env")
        return 1
    pcm = synthesize(QUESTION)
    stt = GroqClient(s.groq_api_key)
    llm = make_llm(s)
    system = system_prompt(*ContextStore().current_texts())
    stt.warm_up()
    llm.prewarm(system)
    stt_ms, ttft, total = [], [], []
    try:
        for i in range(3):
            t0 = time.monotonic()
            text = stt.transcribe(pcm, s.stt_model, s.language)
            t1 = time.monotonic()
            first = None
            answer = []
            for tok in llm.stream(system, build_user_message([Turn("them", text)]), threading.Event()):
                first = first or time.monotonic()
                answer.append(tok)
            t2 = time.monotonic()
            stt_ms.append((t1 - t0) * 1000)
            ttft.append(((first or t2) - t0) * 1000)
            total.append((t2 - t0) * 1000)
            if i == 0:
                print("Heard:     ", text)
                print("Suggestion:", "".join(answer).strip(), "\n")
    except (GroqError, LLMError) as e:
        print("Error:", e)
        return 1
    print(f"STT                    median {statistics.median(stt_ms):.0f} ms")
    print(f"pause -> first word    median {statistics.median(ttft):.0f} ms  (+{s.end_silence_ms} ms pause detection)")
    print(f"pause -> full answer   median {statistics.median(total):.0f} ms")
    print(f"provider: {s.provider}, model: {llm.last_model}, speed: {llm.last_speed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
