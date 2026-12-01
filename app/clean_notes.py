import csv
from pathlib import Path

import numpy as np
import soundfile as sf


PROJECT_ROOT = Path(__file__).resolve().parents[1]

AUDIO_FILE = (
    PROJECT_ROOT
    / "data"
    / "working"
    / "separated"
    / "htdemucs"
    / "sample"
    / "vocals.wav"
)

NOTES_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "original_notes.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "output"
    / "basic_pitch_sample"
    / "cleaned_notes.csv"
)


def read_basic_pitch_notes(path: Path) -> list[dict]:
    notes = []

    with path.open("r", encoding="utf-8") as file:
        next(file)  # Skip header

        for line in file:
            line = line.strip()

            if not line:
                continue

            values = line.split(",")

            notes.append(
                {
                    "start": float(values[0]),
                    "end": float(values[1]),
                    "pitch": int(float(values[2])),
                    "velocity": int(float(values[3])),
                }
            )

    return notes


def calculate_note_rms(
    audio: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
) -> float:
    start_sample = max(0, int(start * sample_rate))
    end_sample = min(len(audio), int(end * sample_rate))

    segment = audio[start_sample:end_sample]

    if len(segment) == 0:
        return 0.0

    return float(np.sqrt(np.mean(segment**2)))


def remove_silent_detections(
    notes: list[dict],
    audio: np.ndarray,
    sample_rate: int,
) -> list[dict]:
    global_rms = float(np.sqrt(np.mean(audio**2)))

    # Reject notes far quieter than the main recording.
    silence_threshold = max(0.002, global_rms * 0.02)

    cleaned = []

    for note in notes:
        note_rms = calculate_note_rms(
            audio,
            sample_rate,
            note["start"],
            note["end"],
        )

        if note_rms >= silence_threshold:
            cleaned.append(note)

    return cleaned


def remove_overlapping_harmonics(notes: list[dict]) -> list[dict]:
    # Process stronger notes first.
    ordered_notes = sorted(
        notes,
        key=lambda note: -note["velocity"],
    )

    accepted = []

    for note in ordered_notes:
        reject = False

        for existing in accepted:
            overlap = max(
                0.0,
                min(note["end"], existing["end"])
                - max(note["start"], existing["start"]),
            )

            if overlap <= 0:
                continue

            shortest_duration = min(
                note["end"] - note["start"],
                existing["end"] - existing["start"],
            )

            overlap_ratio = overlap / shortest_duration
            pitch_difference = abs(note["pitch"] - existing["pitch"])

            # A monophonic lead vocal should not contain simultaneous
            # notes separated by approximately an octave or more.
            if overlap_ratio >= 0.4 and pitch_difference >= 11:
                reject = True
                break

        if not reject:
            accepted.append(note)

    return sorted(accepted, key=lambda note: note["start"])


def merge_adjacent_notes(notes: list[dict]) -> list[dict]:
    merged = []

    for note in notes:
        if not merged:
            merged.append(note.copy())
            continue

        previous = merged[-1]
        gap = note["start"] - previous["end"]

        if note["pitch"] == previous["pitch"] and gap <= 0.04:
            previous["end"] = max(previous["end"], note["end"])
            previous["velocity"] = max(
                previous["velocity"],
                note["velocity"],
            )
        else:
            merged.append(note.copy())

    return merged


def save_notes(notes: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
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
                    note["start"],
                    note["end"],
                    note["pitch"],
                    note["velocity"],
                    note["end"] - note["start"],
                ]
            )


def main() -> None:
    notes = read_basic_pitch_notes(NOTES_FILE)

    audio, sample_rate = sf.read(AUDIO_FILE)

    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    original_count = len(notes)

    notes = remove_silent_detections(
        notes,
        audio,
        sample_rate,
    )

    after_silence_gate = len(notes)

    notes = remove_overlapping_harmonics(notes)
    after_harmonic_filter = len(notes)

    # Do not merge notes yet.
    # Repeated notes and fragmented sustained notes require onset-aware analysis.
    final_count = len(notes)

    save_notes(notes, OUTPUT_FILE)

    print(f"Original detections: {original_count}")
    print(f"After silence removal: {after_silence_gate}")
    print(f"After harmonic removal: {after_harmonic_filter}")
    print(f"After note merging: {final_count}")
    print(f"Created: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
