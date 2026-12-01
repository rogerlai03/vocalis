import csv
import json
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

NOTES_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "cleaned_notes.csv"
)

BEATS_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "sample_beats.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "quantized_notes.csv"
)

SUBDIVISIONS_PER_BEAT = 4  # Sixteenth-note grid


def load_notes() -> list[dict]:
    notes = []

    with NOTES_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            notes.append(
                {
                    "start": float(row["start_time_s"]),
                    "end": float(row["end_time_s"]),
                    "pitch": int(float(row["pitch_midi"])),
                    "velocity": int(float(row["velocity"])),
                }
            )

    return notes


def load_beats() -> tuple[float, np.ndarray]:
    data = json.loads(
        BEATS_FILE.read_text(encoding="utf-8")
    )

    bpm = float(data["estimated_bpm"])

    beat_times = np.array(
        [beat["time_s"] for beat in data["beats"]],
        dtype=float,
    )

    if len(beat_times) < 2:
        raise ValueError("Not enough beats detected.")

    return bpm, beat_times


def time_to_beat_position(
    time_value: float,
    beat_times: np.ndarray,
) -> float:
    beat_positions = np.arange(len(beat_times), dtype=float)

    if time_value < beat_times[0]:
        beat_duration = beat_times[1] - beat_times[0]

        return (
            time_value - beat_times[0]
        ) / beat_duration

    if time_value > beat_times[-1]:
        beat_duration = beat_times[-1] - beat_times[-2]

        return (
            len(beat_times) - 1
            + (time_value - beat_times[-1]) / beat_duration
        )

    return float(
        np.interp(
            time_value,
            beat_times,
            beat_positions,
        )
    )


def quantize_beat(beat_position: float) -> float:
    return (
        round(beat_position * SUBDIVISIONS_PER_BEAT)
        / SUBDIVISIONS_PER_BEAT
    )


def duration_name(duration_beats: float) -> str:
    common_durations = {
        0.25: "sixteenth",
        0.5: "eighth",
        0.75: "dotted eighth",
        1.0: "quarter",
        1.5: "dotted quarter",
        2.0: "half",
        3.0: "dotted half",
        4.0: "whole",
    }

    return common_durations.get(
        round(duration_beats, 2),
        "custom",
    )


def main() -> None:
    notes = load_notes()
    bpm, beat_times = load_beats()

    quantized_notes = []

    minimum_duration = 1 / SUBDIVISIONS_PER_BEAT

    for note in notes:
        raw_start_beat = time_to_beat_position(
            note["start"],
            beat_times,
        )

        raw_end_beat = time_to_beat_position(
            note["end"],
            beat_times,
        )

        start_beat = quantize_beat(raw_start_beat)
        end_beat = quantize_beat(raw_end_beat)

        if end_beat <= start_beat:
            end_beat = start_beat + minimum_duration

        duration_beats = end_beat - start_beat

        quantized_notes.append(
            {
                **note,
                "start_beat": start_beat,
                "end_beat": end_beat,
                "duration_beats": duration_beats,
                "duration_name": duration_name(duration_beats),
            }
        )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "start_time_s",
                "end_time_s",
                "pitch_midi",
                "velocity",
                "start_beat",
                "end_beat",
                "duration_beats",
                "duration_name",
            ],
        )

        writer.writeheader()

        for note in quantized_notes:
            writer.writerow(
                {
                    "start_time_s": round(note["start"], 6),
                    "end_time_s": round(note["end"], 6),
                    "pitch_midi": note["pitch"],
                    "velocity": note["velocity"],
                    "start_beat": note["start_beat"],
                    "end_beat": note["end_beat"],
                    "duration_beats": note["duration_beats"],
                    "duration_name": note["duration_name"],
                }
            )

    print(f"Tempo: {bpm:.2f} BPM")
    print(f"Input notes: {len(notes)}")
    print(f"Quantized notes: {len(quantized_notes)}")
    print(f"Grid: 1/{SUBDIVISIONS_PER_BEAT} beat")
    print(f"Created: {OUTPUT_FILE}")

    print("\nFirst 12 quantized notes:")

    for note in quantized_notes[:12]:
        print(
            f"MIDI {note['pitch']:>3} | "
            f"Beat {note['start_beat']:>5.2f}–"
            f"{note['end_beat']:>5.2f} | "
            f"{note['duration_name']}"
        )


if __name__ == "__main__":
    main()