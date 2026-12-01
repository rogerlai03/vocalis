import csv
import json
from collections import defaultdict
from pathlib import Path

from music21 import (
    clef,
    expressions,
    key,
    meter,
    note,
    stream,
    tempo,
)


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

LYRIC_ALIGNMENT_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "word_note_alignment.json"
)

TECHNIQUE_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "vocal_classifier"
    / "sample_techniques_postprocessed.json"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
)

OUTPUT_MUSICXML = (
    OUTPUT_DIRECTORY
    / "sample_score_annotated.musicxml"
)

OUTPUT_MIDI = (
    OUTPUT_DIRECTORY
    / "sample_score_annotated.mid"
)


def load_notes() -> list[dict]:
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
                    "start_time_s": float(
                        row["start_time_s"]
                    ),
                    "end_time_s": float(
                        row["end_time_s"]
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
    beat_data = json.loads(
        BEATS_FILE.read_text(
            encoding="utf-8"
        )
    )

    return float(
        beat_data["estimated_bpm"]
    )


def load_detected_key() -> key.Key:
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
    alignment_data = json.loads(
        LYRIC_ALIGNMENT_FILE.read_text(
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

            if first_note_id in lyrics_by_note:
                lyrics_by_note[first_note_id] += (
                    f" {word_text}"
                )
            else:
                lyrics_by_note[first_note_id] = (
                    word_text
                )

    return lyrics_by_note


def load_technique_windows() -> list[dict]:
    technique_data = json.loads(
        TECHNIQUE_FILE.read_text(
            encoding="utf-8"
        )
    )

    return technique_data["predictions"]


def calculate_overlap(
    note_start: float,
    note_end: float,
    window_start: float,
    window_end: float,
) -> float:
    return max(
        0.0,
        min(note_end, window_end)
        - max(note_start, window_start),
    )


def assign_technique_to_note(
    detected_note: dict,
    technique_windows: list[dict],
) -> dict | None:
    scores = defaultdict(float)
    confidence_totals = defaultdict(float)
    overlap_totals = defaultdict(float)

    for window in technique_windows:
        label = window["final_label"]

        if label in {
            "uncertain",
            "silence",
        }:
            continue

        overlap = calculate_overlap(
            detected_note["start_time_s"],
            detected_note["end_time_s"],
            float(window["start_time_s"]),
            float(window["end_time_s"]),
        )

        if overlap <= 0:
            continue

        confidence = float(
            window["confidence"]
        )

        scores[label] += (
            overlap * confidence
        )

        confidence_totals[label] += (
            confidence * overlap
        )

        overlap_totals[label] += overlap

    if not scores:
        return None

    best_label = max(
        scores,
        key=scores.get,
    )

    average_confidence = (
        confidence_totals[best_label]
        / overlap_totals[best_label]
    )

    return {
        "label": best_label,
        "confidence": average_confidence,
    }


def create_technique_expression(
    label: str,
    confidence: float,
) -> expressions.TextExpression:
    readable_label = label.replace(
        "_",
        " ",
    ).title()

    label_text = (
        f"{readable_label} "
        f"({confidence:.0%})"
    )

    text_expression = (
        expressions.TextExpression(
            label_text
        )
    )

    text_expression.placement = "above"
    text_expression.style.fontSize = 9
    text_expression.style.fontStyle = "italic"

    return text_expression


def main() -> None:
    detected_notes = load_notes()
    detected_bpm = load_tempo()
    detected_key = load_detected_key()
    lyrics_by_note = load_lyrics_by_note()
    technique_windows = load_technique_windows()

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

    # Display a whole-number tempo while retaining the
    # precise detected BPM for MIDI playback.
    displayed_bpm = int(
        round(detected_bpm)
    )

    vocal_part.insert(
        0,
        tempo.MetronomeMark(
            number=displayed_bpm,
            numberSounding=detected_bpm,
        ),
    )

    vocal_part.insert(
        0,
        detected_key,
    )

    previous_technique = None
    annotation_count = 0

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

        vocal_part.insert(
            detected_note["start_beat"],
            musical_note,
        )

        technique_result = (
            assign_technique_to_note(
                detected_note,
                technique_windows,
            )
        )

        if technique_result is None:
            continue

        technique_label = (
            technique_result["label"]
        )

        confidence = float(
            technique_result["confidence"]
        )

        # Insert a new label only when the
        # predicted technique changes.
        if technique_label == previous_technique:
            continue

        technique_expression = (
            create_technique_expression(
                technique_label,
                confidence,
            )
        )

        # Insert the text directly into the stream.
        vocal_part.insert(
            detected_note["start_beat"],
            technique_expression,
        )

        previous_technique = technique_label
        annotation_count += 1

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
        f"Notes written: "
        f"{len(detected_notes)}"
    )

    print(
        f"Technique annotations: "
        f"{annotation_count}"
    )

    print(
        f"Displayed tempo: "
        f"{displayed_bpm} BPM"
    )

    print(
        f"Detected tempo: "
        f"{detected_bpm:.3f} BPM"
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