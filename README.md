# Meeting Copilot Lite

Live reply suggestions for freelancer client calls on Windows. When the client
stops talking, the window shows what you could say next, written from your
profile and the client's brief.

Built to replace the NexQ-based `Freelence Copilot` fork, which was slow and
unreliable (CPU Whisper in batch mode, keyword-gated triggers, a local model on
a shared 6 GB GPU, fragile audio routing).

## How it works

```
Mic (WASAPI) ──────► VAD ─► Groq Whisper ─┐
                                          ├─► transcript ─► client turn? ─► Claude (streamed) ─► window
Speakers loopback ─► VAD ─► Groq Whisper ─┘
```

- **Two separate streams.** Your mic and the speaker loopback are opened
  directly. Nothing switches the Windows default device, and neither stream can
  take over the other.
- **Turn end = 600 ms pause.** There are no question keywords. Any client turn
  of 3+ words triggers a suggestion, and the model replies `—` when nothing
  needs answering.
- **Claude writes the suggestions; Groq only transcribes.** Claude has no
  audio input, and Groq's hosted Whisper is the fastest free option.
- **Local Whisper backup.** If Groq hits its free-tier limit or the internet
  drops, transcription moves to Whisper on this PC (GPU if available) and
  returns to Groq when the limit resets. The status line says which one is in use.
- **Streaming reply.** The first words show while the rest is still being
  generated. A new client turn cancels the old suggestion.
- **Readable suggestions.** One short sentence per line. When the client asks
  several things in a row, each gets its own block with a small heading.
- **Arabic panel.** Each client turn is translated in a separate request beside
  the suggestion, so it never delays it. Untick **Arabic** to turn it off.
- **Profiles and clients inside the app.** Pick them from the lists at the top;
  **Edit** and **New** open an editor in the window. Files live in
  `context/profiles/` and `context/clients/`.

Target: the first suggested words about 1–2 s after the client stops talking.
`bench.py` measures it on your connection.

## Setup

```bash
py -3.12 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env
```

Put two keys in `.env`: `ANTHROPIC_API_KEY` (Claude, for suggestions) and
`GROQ_API_KEY` (free at https://console.groq.com/keys, for transcription). Then:

```bash
.venv\Scripts\python bench.py   # latency check, no call needed
.venv\Scripts\python app.py     # or double-click run.bat
```

Pick your profile and client at the top, and use **Edit** / **New** to fill them in before a call.

To configure multiple Groq keys from the same account, set
`GROQ_API_KEY=first_key,second_key,third_key` in `.env` and restart the app.
Transcription stays on the current key until Groq returns HTTP 429. The app
retries the same clip with the next available key and keeps using it. Keys
become available again after their cooldown. If all keys are rate-limited,
the configured local Whisper fallback takes over. Groq keys in the same
organization share its rate limits.

## Call types

Pick one at the top of the window. Each remembers its own brief.

| Call type | Who you're talking to | Brief | What the suggestions do |
|---|---|---|---|
| Client call | a client | Client brief (job post, proposal) | answer every question, facts only from your profile and the brief |
| Team call | a teammate | Project notes (e.g. `BlueBug review scraper`) | colleague tone, uses the project notes, says "I'll check" instead of guessing; replies in Egyptian Arabic if they speak it |
| English session | a class, meetup or meeting | Session topic | simple natural English; if your last sentence had a mistake, a ✎ line shows the corrected version |
| Presentation | evaluators or an audience | Presentation notes | answers every question (even ones asked to someone else), from the notes first, natural answers beyond them |

Arabic speech isn't translated again; it shows on the left as it was said.

## Before a meeting

- **Prepare…** (next to the brief): give the meeting a name, say who it's with and what you want,
  and add files or a whole folder. The notes come back in a fixed shape: who, goal, **opening line**,
  background explained simply, the problem, key facts, your position, likely questions with answers,
  next steps, and what to check. Review them, fix anything wrong, then Save.
  `.env` and key files are skipped, and keys found in the text are removed before anything is sent.
- **Opening line:** on Start, if the selected brief has notes, the first suggestion is how to open the
  meeting (a greeting by name, then the main point or your first question). **Suggest now** before
  anyone has spoken does the same.

## Saved meetings

Every meeting is saved while you talk, one line at a time, in `context/transcripts/`
(`<date> <time> - <brief>.md`): what each side said with the time, and the copilot's
suggestions as `>` lines. Stop and Start again with the same notes within 20 minutes
and it stays in the same file. **Saved meetings** (above the conversation) opens the folder.
The folder is in `.gitignore`.

## Models and speed

- **Gemini** (`LLM_PROVIDER=gemini`, key from https://aistudio.google.com/apikey):
  live replies from `gemini-3.5-flash-lite` with minimal thinking (fastest, cheapest),
  notes from **Prepare…** by `gemini-3.8-flash` (better quality, used once per meeting).
  Gemini caches the repeated start of the prompt by itself.
- **Claude** (`LLM_PROVIDER=claude`): `LLM_MODEL`, with **⚡ Fast** for Opus 5.5 (twice as fast, twice the price).
  The Fast box only shows with Claude.
- On **Start** and whenever you change the call type, profile or brief, the connection is opened
  (and, with Claude, the rules are cached) before the first question.

## Audio tips

- Use **headphones**. On speakers your mic also hears the client.
- Bluetooth headsets: in Meet/Zoom/Teams, pick your **laptop mic** and the
  headset as **speaker only**. If the headset mic is in use, Windows switches it
  to "Hands-Free" mode and the loopback goes silent.
- If a device drops mid-call, the status line says so. Press Stop, then Start.

## Settings (`.env`)

| Key | Default | Notes |
|---|---|---|
| `LLM_MODEL` | `claude-opus-5-5` | `claude-haiku-5-5` is faster and much cheaper; compare with `bench.py` |
| `LLM_EFFORT` | `low` | How much Claude thinks before replying. Higher = slower |
| `STT_MODEL` | `whisper-large-v3-turbo` | |
| `LANGUAGE` | auto | `en` or `ar` to force a language |
| `END_SILENCE_MS` | 600 | Lower = faster, but may cut the client mid-sentence |
| `MIN_TRIGGER_WORDS` | 3 | |
| `TRANSCRIBE_ME` | 1 | `0` halves STT requests on Groq's free tier |
| `TRANSLATE` | 1 | `0` turns the Arabic panel off |
| `TRANSLATE_MODEL` | same as `LLM_MODEL` | `claude-haiku-5-5` is faster and cheaper |
| `LOCAL_FALLBACK` | 1 | `0` disables the local Whisper backup |
| `LOCAL_STT_MODEL` | `small` | `base` is faster on CPU, less accurate |
| `LOCAL_STT_DEVICE` | `auto` | `cuda` or `cpu` to force one |

## Privacy

Audio clips go to Groq for transcription (or stay on this PC while the local
backup is active); the transcript, your profile and the
client brief go to Gemini or Claude for suggestions.
Saved meetings stay on this PC. Don't use this on calls under an NDA
that forbids third-party processing.

## Tests

```bash
.venv\Scripts\python -m pytest -q
```
