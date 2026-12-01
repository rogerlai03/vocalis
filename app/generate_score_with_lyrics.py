import csv
import json
from pathlib import Path

from music21 import clef, key, meter, note, stream, tempo


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOTES_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "quantized_notes.csv"
)

KEY_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_key.json"
)

BEATS_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_beats.json"
)

ALIGNMENT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "word_note_alignment.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
)

OUTPUT_MUSICXML = (
    OUTPUT_DIRECTORY
    / "sample_score_with_lyrics.musicxml"
)

OUTPUT_MIDI = (
    OUTPUT_DIRECTORY
    / "sample_score_with_lyrics.mid"
)


def load_notes() -> list[dict]:
    """Load quantized vocal notes."""

    detected_notes = []

    with NOTES_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for index, row in enumerate(reader, start=1):
            detected_notes.append(
                {
                    "note_id": f"note_{index:03d}",
                    "pitch": int(
                        float(row["pitch_midi"])
                    ),
                    "start_beat": float(
                        row["start_beat"]
                    ),
                    "duration_beats": float(
                        row["duration_beats"]
                    ),
                }
            )

    return sorted(
        detected_notes,
        key=lambda item: item["start_beat"],
    )


def load_tempo() -> float:
    """Load automatically detected tempo."""

    beat_data = json.loads(
        BEATS_FILE.read_text(
            encoding="utf-8"
        )
    )

    return float(
        beat_data["estimated_bpm"]
    )


def load_detected_key() -> key.Key:
    """Load the detected key using readable spelling."""

    key_data = json.loads(
        KEY_FILE.read_text(
            encoding="utf-8"
        )
    )

    tonic = key_data["tonic"]
    mode = key_data["mode"]

    major_names = {
        "C#": "D-",
        "D#": "E-",
        "G#": "A-",
        "A#": "B-",
    }

    minor_names = {
        "D#": "E-",
        "A#": "B-",
    }

    if mode == "major":
        tonic = major_names.get(
            tonic,
            tonic,
        )
    else:
        tonic = minor_names.get(
            tonic,
            tonic,
        )

    return key.Key(
        tonic,
        mode,
    )


def load_lyrics_by_note() -> dict[str, str]:
    """
    Map each word to the first note assigned to it.

    Words spanning multiple notes are displayed only beneath
    the first note for this baseline version.
    """

    alignment_data = json.loads(
        ALIGNMENT_FILE.read_text(
            encoding="utf-8"
        )
    )

    lyrics_by_note = {}

    for line in alignment_data["lines"]:
        for word in line["words"]:
            note_ids = word["note_ids"]

            if not note_ids:
                continue

            first_note_id = note_ids[0]
            word_text = word["text"]

            # Handle the unlikely case where multiple words
            # have been assigned to the same note.
            if first_note_id in lyrics_by_note:
                lyrics_by_note[first_note_id] += (
                    f" {word_text}"
                )
            else:
                lyrics_by_note[first_note_id] = (
                    word_text
                )

    return lyrics_by_note


def main() -> None:
    detected_notes = load_notes()
    detected_bpm = load_tempo()
    detected_key = load_detected_key()
    lyrics_by_note = load_lyrics_by_note()

    score = stream.Score()

    vocal_part = stream.Part()
    vocal_part.id = "Lead Vocal"
    vocal_part.partName = "Lead Vocal"

    vocal_part.insert(
        0,
        clef.TrebleClef(),
    )

    vocal_part.insert(
        0,
        meter.TimeSignature("4/4"),
    )

    vocal_part.insert(
        0,
        tempo.MetronomeMark(
            number=detected_bpm
        ),
    )

    vocal_part.insert(
        0,
        detected_key,
    )

    lyric_count = 0

    for detected_note in detected_notes:
        musical_note = note.Note(
            detected_note["pitch"]
        )

        musical_note.duration.quarterLength = (
            detected_note["duration_beats"]
        )

        note_id = detected_note["note_id"]

        if note_id in lyrics_by_note:
            musical_note.addLyric(
                lyrics_by_note[note_id]
            )

            lyric_count += 1

        vocal_part.insert(
            detected_note["start_beat"],
            musical_note,
        )

    score.insert(
        0,
        vocal_part,
    )

    notated_score = score.makeNotation(
        inPlace=False,
        bestClef=False,
    )

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    notated_score.write(
        "musicxml",
        fp=str(OUTPUT_MUSICXML),
    )

    notated_score.write(
        "midi",
        fp=str(OUTPUT_MIDI),
    )

    print(
        f"Notes written: {len(detected_notes)}"
    )

    print(
        f"Words placed: {lyric_count}"
    )

    print(
        f"Tempo: {detected_bpm:.2f} BPM"
    )

    print(
        f"Key: {detected_key.tonic.name} "
        f"{detected_key.mode}"
    )

    print(
        f"Created: {OUTPUT_MUSICXML}"
    )

    print(
        f"Created: {OUTPUT_MIDI}"
    )


if __name__ == "__main__":
    main()