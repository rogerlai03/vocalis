import csv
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

ONSETS_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "vocal_onsets.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "refined_notes.csv"
)


def read_notes() -> list[dict]:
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

    return sorted(notes, key=lambda note: note["start"])


def read_onsets() -> list[dict]:
    onsets = []

    with ONSETS_FILE.open("r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            onsets.append(
                {
                    "time": float(row["time_s"]),
                    "strength": float(row["strength"]),
                }
            )

    return onsets


def has_strong_onset(
    time_value: float,
    onsets: list[dict],
    strength_threshold: float,
    tolerance: float = 0.08,
) -> bool:
    return any(
        abs(onset["time"] - time_value) <= tolerance
        and onset["strength"] >= strength_threshold
        for onset in onsets
    )


def refine_notes(
    notes: list[dict],
    onsets: list[dict],
) -> tuple[list[dict], list[tuple]]:
    strengths = [onset["strength"] for onset in onsets]

    strength_threshold = (
        float(np.percentile(strengths, 65))
        if strengths
        else float("inf")
    )

    refined = []
    merged_pairs = []

    for note in notes:
        if not refined:
            refined.append(note.copy())
            continue

        previous = refined[-1]
        gap = note["start"] - previous["end"]

        same_pitch = note["pitch"] == previous["pitch"]
        close_together = -0.02 <= gap <= 0.05

        onset_at_second_note = has_strong_onset(
            note["start"],
            onsets,
            strength_threshold,
        )

        if same_pitch and close_together and not onset_at_second_note:
            old_end = previous["end"]

            previous["end"] = max(
                previous["end"],
                note["end"],
            )

            previous["velocity"] = max(
                previous["velocity"],
                note["velocity"],
            )

            merged_pairs.append(
                (
                    previous["pitch"],
                    old_end,
                    note["start"],
                    note["end"],
                )
            )
        else:
            refined.append(note.copy())

    return refined, merged_pairs


def save_notes(notes: list[dict]) -> None:
    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "start_time_s",
                "end_time_s",
                "pitch_midi",
                "velocity",
                "duration_s",
            ]
        )

        for note in notes:
            writer.writerow(
                [
                    round(note["start"], 6),
                    round(note["end"], 6),
                    note["pitch"],
                    note["velocity"],
                    round(note["end"] - note["start"], 6),
                ]
            )


def main() -> None:
    notes = read_notes()
    onsets = read_onsets()

    refined_notes, merged_pairs = refine_notes(
        notes,
        onsets,
    )

    save_notes(refined_notes)

    print(f"Input notes: {len(notes)}")
    print(f"Selective merges: {len(merged_pairs)}")
    print(f"Output notes: {len(refined_notes)}")
    print(f"Created: {OUTPUT_FILE}")

    if merged_pairs:
        print("\nMerged note fragments:")

        for pitch, previous_end, start, end in merged_pairs:
            print(
                f"MIDI {pitch}: "
                f"{previous_end:.3f}s + "
                f"{start:.3f}s–{end:.3f}s"
            )


if __name__ == "__main__":
    main()