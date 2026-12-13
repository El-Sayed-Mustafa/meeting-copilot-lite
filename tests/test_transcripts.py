from datetime import datetime, timedelta

from copilot.transcripts import TranscriptLog


def test_no_file_until_something_is_said(tmp_path):
    log = TranscriptLog(tmp_path)
    log.begin("Walmart runner", "Team call", "Me")
    assert log.end() is None
    assert list(tmp_path.iterdir()) == []


def test_lines_and_suggestions_are_written_at_once(tmp_path):
    log = TranscriptLog(tmp_path)
    log.begin("Walmart: runner?", "Team call", "Me")
    log.turn("Teammate", "Why   stop after\nthree tries?")
    log.suggestion("» Stopping\nHmm, more tries get us blocked.\n")
    log.turn("You", "Because Walmart gets stricter.")
    path = log.path
    assert path.name.endswith(" - Walmart runner.md")  # : and ? can't be in a file name
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Walmart: runner?\n\nTeam call · ")
    assert "Teammate:** Why stop after three tries?" in text
    assert "> » Stopping  \n> Hmm, more tries get us blocked.  \n" in text
    assert text.index("Teammate:") < text.index("> Hmm") < text.index("You:**")


def test_start_again_keeps_the_same_meeting_file(tmp_path):
    log = TranscriptLog(tmp_path)
    log.begin("A", "Team call", "Me")
    log.turn("You", "one")
    first = log.path
    log.begin("A", "Team call", "Me")      # Stop, then Start again
    log.turn("You", "two")
    assert log.path == first
    log._last -= timedelta(hours=1)        # much later: a new meeting
    log.begin("A", "Team call", "Me")
    log.turn("You", "three")
    assert log.path != first
    log.begin("B", "Team call", "Me")      # other notes: a new meeting
    log.turn("You", "four")
    assert len(list(tmp_path.iterdir())) == 3
