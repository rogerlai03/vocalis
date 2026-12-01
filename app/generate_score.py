import csv
import json
from pathlib import Path

from music21 import clef, key, meter, note, stream, tempo


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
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

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
)

OUTPUT_MUSICXML = (
    OUTPUT_DIRECTORY
    / "sample_score.musicxml"
)

OUTPUT_MIDI = (
    OUTPUT_DIRECTORY
    / "sample_score.mid"
)


def load_notes() -> list[dict]:
    """Load the quantized vocal notes from CSV."""

    detected_notes = []

    with INPUT_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            detected_notes.append(
                {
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
    """Load the automatically detected tempo."""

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

    # Convert uncommon sharp spellings into
    # their more readable flat equivalents.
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


def main() -> None:
    detected_notes = load_notes()
    detected_bpm = load_tempo()
    detected_key = load_detected_key()

    score = stream.Score()

    vocal_part = stream.Part()
    vocal_part.id = "Lead Vocal"
    vocal_part.partName = "Lead Vocal"

    # Keep one fixed treble clef throughout
    # the entire vocal score.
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

    for detected_note in detected_notes:
        musical_note = note.Note(
            detected_note["pitch"]
        )

        musical_note.duration.quarterLength = (
            detected_note["duration_beats"]
        )

        vocal_part.insert(
            detected_note["start_beat"],
            musical_note,
        )

    score.insert(
        0,
        vocal_part,
    )

    # Create measures, rests and ties.
    # bestClef=False prevents automatic
    # clef changes inside the score.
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
        f"Notes written: "
        f"{len(detected_notes)}"
    )

    print(
        f"Tempo: "
        f"{detected_bpm:.2f} BPM"
    )

    print(
        f"Key: "
        f"{detected_key.tonic.name} "
        f"{detected_key.mode}"
    )

    print(
        f"Created: "
        f"{OUTPUT_MUSICXML}"
    )

    print(
        f"Created: "
        f"{OUTPUT_MIDI}"
    )


if __name__ == "__main__":
    main()